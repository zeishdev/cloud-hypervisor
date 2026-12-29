// Copyright © 2026 Contributors to the Cloud Hypervisor project
//
// SPDX-License-Identifier: Apache-2.0
//

//! Maps the pages that the guest needs first before a copy-on-write restore
//! hands it control, because each one costs a VM exit and a host page fault
//! otherwise. An optional file beside the memory file lists them. All of this
//! is an optimization: the guest faults in whatever is not mapped here.
//!
//! An on-demand restore uses the list if it comes with the content of the pages.
//! Its memory file can still be loading from another host then.

use std::fs::File;
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};
use std::{io, thread};

use log::{info, warn};
use serde::Deserialize;
use vm_allocator::GuestRegion;
use vm_allocator::page_size::get_page_size;
use vm_memory::bitmap::AtomicBitmap;
use vm_memory::{GuestAddress, GuestMemoryBackend as _, GuestRegionCollection};
use vm_migration::protocol::MemoryRangeTable;

use crate::cpu::Vcpu;
use crate::uffd::{self, Uffd, UffdRange};

// The regions as they are at the restore. Those that are added later do not count.
type GuestMemory = GuestRegionCollection<GuestRegion>;

pub(crate) const PAGE_LIST_FILENAME: &str = "memory-pages";

const MAX_LIST_BYTES: u64 = 16 << 20;
// Small enough that a slow disk cannot hold up the guest for long.
const PIECE_BYTES: u64 = 1 << 20;
// Pages that are not in the page cache wait for the disk. The guest does not
// need all of them at once, so it starts after this time at the latest.
const TIME_LIMIT: Duration = Duration::from_millis(100);
// Covers the first answer of the guest and its first command, also on a slow disk.
// The recorder has to be done by then.
const RECORD_TIME: Duration = Duration::from_secs(60);
// Covers the first commands of the guest, also on a slow disk. What runs after
// them needs many pages that no list has, and gets them faster in large reads.
const SMALL_READS_TIME: Duration = Duration::from_secs(8);
const MAX_THREADS: usize = 4;
// Each piece can become two more mappings, and Linux allows 65530 by default.
const MAX_PACKED_PIECES: usize = 20_000;
// The limit of preadv(2).
const MAX_IOVECS: usize = 1024;

// The pages of a memory file in the order in which the guest needs them.
#[derive(Deserialize)]
struct PageList {
    file_bytes: u64,
    ranges: Vec<PageRange>,
    // The used pages of this restore become the list of later ones.
    #[serde(default)]
    record: bool,
    // A file with the content of all ranges, one after the other in this order.
    // A relative path starts at the directory of the list.
    data: Option<PathBuf>,
    // An unlisted page brings only the usual readahead and not 2 MiB in the first
    // seconds. The guest needs few of them then, and where free memory is scattered
    // the host moves pages around to find 2 MiB, which stops the vCPUs again and again.
    #[serde(default)]
    small_reads: bool,
}

#[derive(Deserialize)]
struct PageRange {
    offset: u64,
    length: u64,
    // The guest writes to these pages.
    #[serde(default)]
    written: bool,
}

impl PageList {
    fn read(directory: &Path, file_bytes: u64) -> io::Result<Self> {
        let file = File::open(directory.join(PAGE_LIST_FILENAME))?;
        if file.metadata()?.len() > MAX_LIST_BYTES {
            return Err(io::Error::other("the list is too large"));
        }
        let list: Self = serde_json::from_reader(io::BufReader::new(file))?;
        if list.file_bytes != file_bytes {
            return Err(io::Error::other("the list is for another memory file"));
        }
        Ok(list)
    }
}

struct Piece {
    gpa: u64,
    host_addr: usize,
    len: u64,
    written: bool,
    populated: AtomicBool,
}

/// Guest memory whose host pages are mapped, or still being mapped.
pub(crate) struct RestorePages {
    pieces: Vec<Piece>,
    next: AtomicUsize,
    // Keeps the mappings that the pieces point into.
    _guest_memory: GuestMemory,
}

impl RestorePages {
    /// Maps the listed pages in this process. Returns None if there are none.
    /// What takes longer than the time limit continues while the guest runs.
    /// After an error the memory file has to be mapped again.
    ///
    /// The descriptor keeps Linux from mapping the neighbors of a used page along,
    /// see `uffd::map_single_pages`. It has to stay open while the guest runs.
    pub(crate) fn populate(
        directory: &Path,
        file_bytes: u64,
        guest_memory: &GuestMemory,
        saved_regions: &MemoryRangeTable,
        thp: bool,
    ) -> io::Result<(Option<Arc<Self>>, Option<OwnedFd>)> {
        let started = Instant::now();
        let (pages, list) = match Self::load(directory, file_bytes, guest_memory, saved_regions) {
            Ok(loaded) => loaded,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok((None, None)),
            Err(e) => {
                warn!("Restore (mode=copyonwrite): cannot use the page list: {e}");
                return Ok((None, None));
            }
        };
        if list.record {
            let single_pages = pages.map_single_pages();
            return Ok((None, single_pages));
        }
        let whole = if list.small_reads {
            let whole = Self {
                pieces: whole_file(guest_memory, saved_regions, file_bytes)?,
                next: AtomicUsize::new(0),
                _guest_memory: guest_memory.clone(),
            };
            whole.advise(libc::MADV_NOHUGEPAGE);
            Some(whole)
        } else {
            None
        };
        // The listed pages are mapped before this, because it is faster with neighbors.
        let map_single_pages = || {
            let whole = whole?;
            let single_pages = whole.without_neighbors();
            if thp {
                whole.advise_later(SMALL_READS_TIME, libc::MADV_HUGEPAGE);
            }
            single_pages
        };
        if let Some(data) = list.data {
            pages.fill(&File::open(directory.join(data))?, guest_memory)?;
            info!(
                "Restore (mode=copyonwrite): read {} packed bytes in {:?}",
                pages.bytes(true),
                started.elapsed()
            );
            return Ok((Some(Arc::new(pages)), map_single_pages()));
        }
        let pages = Arc::new(pages);
        let (done, finished) = mpsc::channel::<()>();
        for _ in 0..max_threads() {
            let pages = Arc::clone(&pages);
            let done = done.clone();
            let _ = thread::Builder::new()
                .name("restore_pages".to_string())
                .spawn(move || {
                    while let Some(piece) =
                        pages.pieces.get(pages.next.fetch_add(1, Ordering::Relaxed))
                    {
                        piece.populate();
                    }
                    drop(done);
                });
        }
        drop(done);
        // Nothing is sent: this waits until the last thread is done.
        let _ = finished.recv_timeout(TIME_LIMIT);
        let single_pages = map_single_pages();
        info!(
            "Restore (mode=copyonwrite): mapped {} of {} listed bytes in {:?}",
            pages.bytes(true),
            pages.bytes(false),
            started.elapsed()
        );
        Ok((Some(pages), single_pages))
    }

    // Replaces the listed pages of the memory file with those of the packed file.
    // That takes a few large reads, where the memory file takes one for each place.
    //
    // The guest gets its own copy of the pages that it writes to. If they were
    // mapped from the file, its first write to each would cost a VM exit and a page
    // fault. The others stay mapped from the file, so that they do not count as
    // changed in a delta snapshot.
    fn fill(&self, data: &File, guest_memory: &GuestMemory) -> io::Result<()> {
        if self.pieces.len() > MAX_PACKED_PIECES {
            return Err(io::Error::other("the list has too many ranges"));
        }
        let total_bytes = self.bytes(false);
        if data.metadata()?.len() != total_bytes {
            return Err(io::Error::other("the packed pages do not fit the list"));
        }
        if self.pieces.is_empty() {
            return Ok(());
        }
        advise_willneed(data, total_bytes);
        // Neighbors of the same kind, and where the packed file has them.
        let mut batches: Vec<(u64, &[Piece])> = Vec::new();
        let (mut offset, mut start, mut len) = (0, 0, 0);
        for (index, piece) in self.pieces.iter().enumerate() {
            if index > start
                && (piece.written != self.pieces[start].written
                    || len + piece.len > PIECE_BYTES
                    || index - start == MAX_IOVECS)
            {
                batches.push((offset, &self.pieces[start..index]));
                (offset, start, len) = (offset + len, index, 0);
            }
            let source = (!piece.written).then_some((data, offset + len));
            piece.map(source, guest_memory)?;
            len += piece.len;
        }
        batches.push((offset, &self.pieces[start..]));

        let next = AtomicUsize::new(0);
        let work = || -> io::Result<()> {
            while let Some((offset, pieces)) = batches.get(next.fetch_add(1, Ordering::Relaxed)) {
                if pieces[0].written {
                    read_pieces(data, *offset, pieces)?;
                } else {
                    pieces.iter().for_each(Piece::populate);
                }
            }
            Ok(())
        };
        on_threads(work)
    }

    // A mapping with MADV_HUGEPAGE reads 2 MiB of the memory file for each page
    // fault, even with MADV_RANDOM. That advice does nothing else for it: the
    // private copies of a file's pages are never huge.
    //
    // Without readahead only the pages that the guest uses get mapped, so that
    // the list made from them is short. A thread turns readahead on again once
    // the list must be complete.
    fn map_single_pages(self) -> Option<OwnedFd> {
        // Fails if the kernel has no huge pages.
        self.advise(libc::MADV_NOHUGEPAGE);
        self.advise(libc::MADV_RANDOM);
        let single_pages = self.without_neighbors();
        self.advise_later(RECORD_TIME, libc::MADV_NORMAL);
        single_pages
    }

    fn without_neighbors(&self) -> Option<OwnedFd> {
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        for piece in &self.pieces {
            let start = piece.host_addr as u64;
            match ranges.last_mut() {
                Some((last, len)) if *last + *len == start => *len += piece.len,
                _ => ranges.push((start, piece.len)),
            }
        }
        uffd::map_single_pages(&ranges)
            .inspect_err(|e| {
                info!("Restore (mode=copyonwrite): used pages bring their neighbors: {e}");
            })
            .ok()
    }

    fn advise(&self, advice: libc::c_int) {
        for piece in &self.pieces {
            piece.advise(advice);
        }
    }

    fn advise_later(self, delay: Duration, advice: libc::c_int) {
        let _ = thread::Builder::new()
            .name("restore_pages".to_string())
            .spawn(move || {
                thread::sleep(delay);
                self.advise(advice);
            });
    }

    fn load(
        directory: &Path,
        file_bytes: u64,
        guest_memory: &GuestMemory,
        saved_regions: &MemoryRangeTable,
    ) -> io::Result<(Self, PageList)> {
        let list = PageList::read(directory, file_bytes)?;
        let mut pieces = Vec::with_capacity(list.ranges.len());
        for range in &list.ranges {
            push_pieces(&mut pieces, guest_memory, saved_regions, range)?;
        }
        if list.record {
            pieces = whole_file(guest_memory, saved_regions, file_bytes)?;
        }
        let pages = Self {
            pieces,
            next: AtomicUsize::new(0),
            _guest_memory: guest_memory.clone(),
        };
        Ok((pages, list))
    }

    fn bytes(&self, populated_only: bool) -> u64 {
        self.pieces
            .iter()
            .filter(|piece| !populated_only || piece.populated.load(Ordering::Relaxed))
            .map(|piece| piece.len)
            .sum()
    }

    /// Maps the pages in the second-level page table, with one thread for each
    /// of the vCPUs, which must have their state and must not run yet.
    pub(crate) fn map_in_guest(&self, vcpus: &[Arc<Mutex<Vcpu>>]) {
        let started = Instant::now();
        let next = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let work = |vcpu: &Arc<Mutex<Vcpu>>| {
            let vcpu = vcpu.lock().unwrap();
            while !failed.load(Ordering::Relaxed)
                && started.elapsed() < TIME_LIMIT
                && let Some(piece) = self.pieces.get(next.fetch_add(1, Ordering::Relaxed))
            {
                if !piece.populated.load(Ordering::Acquire) {
                    continue;
                }
                if let Err(e) = vcpu
                    .hypervisor_vcpu()
                    .pre_fault_memory(piece.gpa, piece.len)
                    && !failed.swap(true, Ordering::Relaxed)
                {
                    // Linux before 6.11 cannot do it.
                    info!("Restore (mode=copyonwrite): the guest maps its pages itself: {e:?}");
                }
            }
        };
        let Some((first, others)) = vcpus.split_first() else {
            return;
        };
        thread::scope(|s| {
            for vcpu in others.iter().take(MAX_THREADS - 1) {
                let _ = thread::Builder::new().spawn_scoped(s, || work(vcpu));
            }
            work(first);
        });
        if !failed.into_inner() {
            info!(
                "Restore (mode=copyonwrite): mapped the pages in the guest in {:?}",
                started.elapsed()
            );
        }
    }
}

// A part of guest memory and where the packed file has its content.
struct PackedPiece {
    data_offset: u64,
    range: usize,
    range_offset: u64,
    len: u64,
}

/// Copies the listed pages into the guest memory of an on-demand restore, before
/// the guest runs, and marks them as served. Returns how many bytes that were, or
/// 0 without a list or without the content of its pages.
///
/// The pages have to go through the userfaultfd: a plain write to missing memory
/// can bring in a huge page, whose other parts would never be loaded then. A page
/// that is not copied because of an error stays missing and is served later.
pub(crate) fn copy_packed_pages(
    directory: &Path,
    uffd: &Uffd,
    served: &[AtomicBitmap],
    remaining: &AtomicU64,
) -> io::Result<u64> {
    let ranges = uffd.ranges();
    let file_bytes = ranges
        .iter()
        .map(|range| range.source_offset + range.length)
        .max()
        .unwrap_or(0);
    let list = match PageList::read(directory, file_bytes) {
        Ok(list) => list,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e),
    };
    let Some(data) = &list.data else {
        return Ok(0);
    };
    let data = File::open(directory.join(data))?;
    let pieces = packed_pieces(&list.ranges, ranges)?;
    if data.metadata()?.len() != list.ranges.iter().map(|range| range.length).sum::<u64>() {
        return Err(io::Error::other("the packed pages do not fit the list"));
    }

    // Consecutive pieces share one read.
    let mut batches: Vec<&[PackedPiece]> = Vec::new();
    let mut start = 0;
    for (index, piece) in pieces.iter().enumerate() {
        if piece.data_offset + piece.len - pieces[start].data_offset > PIECE_BYTES {
            batches.push(&pieces[start..index]);
            start = index;
        }
    }
    if start < pieces.len() {
        batches.push(&pieces[start..]);
    }
    let next = AtomicUsize::new(0);
    let work = || -> io::Result<()> {
        let mut buffer = vec![0u8; PIECE_BYTES as usize];
        while let Some(batch) = batches.get(next.fetch_add(1, Ordering::Relaxed)) {
            let first = batch[0].data_offset;
            let last = &batch[batch.len() - 1];
            let content = &mut buffer[..(last.data_offset + last.len - first) as usize];
            data.read_exact_at(content, first)?;
            for piece in *batch {
                let source = &content[(piece.data_offset - first) as usize..][..piece.len as usize];
                uffd::copy(
                    uffd.fd(),
                    ranges[piece.range].host_addr + piece.range_offset,
                    source.as_ptr(),
                    piece.len,
                )?;
                // Holes of the memory file count as served already.
                let (served, page_size) = (&served[piece.range], ranges[piece.range].page_size);
                let pages =
                    piece.range_offset / page_size..(piece.range_offset + piece.len) / page_size;
                let new = pages
                    .filter(|&page| !served.is_bit_set(page as usize))
                    .count();
                served.set_addr_range(piece.range_offset as usize, piece.len as usize);
                remaining.fetch_sub(new as u64, Ordering::Relaxed);
            }
        }
        Ok(())
    };
    on_threads(work)?;
    Ok(pieces.iter().map(|piece| piece.len).sum())
}

// Finds the guest memory of the listed ranges and splits what is too large.
fn packed_pieces(listed: &[PageRange], ranges: &[UffdRange]) -> io::Result<Vec<PackedPiece>> {
    let mut pieces = Vec::with_capacity(listed.len());
    let mut data_offset = 0;
    for page_range in listed {
        let end = page_range
            .offset
            .checked_add(page_range.length)
            .ok_or_else(|| io::Error::other("a listed range is too long"))?;
        let mut offset = page_range.offset;
        while offset < end {
            let (index, range) = ranges
                .iter()
                .enumerate()
                .find(|(_, r)| offset >= r.source_offset && offset < r.source_offset + r.length)
                .ok_or_else(|| io::Error::other("a listed range is outside of the memory file"))?;
            let range_offset = offset - range.source_offset;
            let len = (end - offset)
                .min(range.length - range_offset)
                .min(PIECE_BYTES);
            // Only whole pages can be copied. Huge ones are not worth it.
            if !range_offset.is_multiple_of(range.page_size) || !len.is_multiple_of(range.page_size)
            {
                return Err(io::Error::other(
                    "a listed range is not aligned to the pages of guest memory",
                ));
            }
            pieces.push(PackedPiece {
                data_offset,
                range: index,
                range_offset,
                len,
            });
            data_offset += len;
            offset += len;
        }
    }
    Ok(pieces)
}

// Runs work on several threads, one of them this one, and returns the first error.
fn on_threads(work: impl Fn() -> io::Result<()> + Copy + Send) -> io::Result<()> {
    thread::scope(|s| {
        let others: Vec<_> = (1..max_threads())
            .filter_map(|_| thread::Builder::new().spawn_scoped(s, work).ok())
            .collect();
        let own = work();
        others.into_iter().fold(own, |result, thread| {
            let other = thread
                .join()
                .unwrap_or_else(|_| Err(io::Error::other("a thread panicked")));
            result.and(other)
        })
    })
}

fn max_threads() -> usize {
    thread::available_parallelism().map_or(1, |n| n.get().min(MAX_THREADS))
}

// Reads the content of consecutive pieces from one place of the packed file.
fn read_pieces(data: &File, offset: u64, pieces: &[Piece]) -> io::Result<()> {
    let iovecs: Vec<libc::iovec> = pieces
        .iter()
        .map(|piece| libc::iovec {
            iov_base: piece.host_addr as *mut _,
            iov_len: piece.len as usize,
        })
        .collect();
    let len: u64 = pieces.iter().map(|piece| piece.len).sum();
    // SAFETY: the pieces are private memory of the guest, which does not run yet.
    let ret = unsafe {
        libc::preadv(
            data.as_raw_fd(),
            iovecs.as_ptr(),
            iovecs.len() as libc::c_int,
            offset as libc::off_t,
        )
    };
    if ret < 0 {
        return Err(io::Error::last_os_error());
    }
    if ret as u64 != len {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    for piece in pieces {
        piece.populated.store(true, Ordering::Release);
    }
    Ok(())
}

// Triggers sequential readahead of the packed file into the page cache using
// only seccomp-allowed mmap/madvise/munmap syscalls.
fn advise_willneed(data: &File, len: u64) {
    if len == 0 {
        return;
    }
    // SAFETY: maps `data` read-only solely to initiate sequential readahead
    // into the kernel page cache, then unmaps it immediately.
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len as usize,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            data.as_raw_fd(),
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        return;
    }
    // SAFETY: `ptr` was just returned by `mmap` with length `len`.
    unsafe {
        libc::madvise(ptr, len as usize, libc::MADV_WILLNEED);
        libc::munmap(ptr, len as usize);
    }
}

impl Piece {
    // Maps private memory over the piece, from a place in a file or empty.
    fn map(&self, source: Option<(&File, u64)>, guest_memory: &GuestMemory) -> io::Result<()> {
        let (kind, fd, offset) = match source {
            Some((file, offset)) => (0, file.as_raw_fd(), offset),
            None => (libc::MAP_ANONYMOUS, -1, 0),
        };
        let reserve = guest_memory
            .find_region(GuestAddress(self.gpa))
            .map_or(0, |region| region.flags() & libc::MAP_NORESERVE);
        // SAFETY: the piece lies inside guest memory that nothing uses yet and
        // that `RestorePages` keeps mapped.
        let ret = unsafe {
            libc::mmap(
                self.host_addr as *mut _,
                self.len as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_FIXED | kind | reserve,
                fd,
                offset as libc::off_t,
            )
        };
        if ret == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn populate(&self) {
        // A written page becomes the private copy that the guest would cause.
        let advice = if self.written {
            libc::MADV_POPULATE_WRITE
        } else {
            libc::MADV_POPULATE_READ
        };
        if self.advise(advice) {
            self.populated.store(true, Ordering::Release);
        }
    }

    fn advise(&self, advice: libc::c_int) -> bool {
        // SAFETY: the piece lies inside guest memory that `RestorePages` keeps
        // mapped, and none of the advice used here changes its content.
        let ret = unsafe { libc::madvise(self.host_addr as *mut _, self.len as usize, advice) };
        ret == 0
    }
}

fn whole_file(
    guest_memory: &GuestMemory,
    saved_regions: &MemoryRangeTable,
    file_bytes: u64,
) -> io::Result<Vec<Piece>> {
    let whole = PageRange {
        offset: 0,
        length: file_bytes,
        written: false,
    };
    let mut pieces = Vec::new();
    push_pieces(&mut pieces, guest_memory, saved_regions, &whole)?;
    Ok(pieces)
}

// Finds the guest memory for one part of the memory file, which holds the saved
// regions one after the other.
fn push_pieces(
    pieces: &mut Vec<Piece>,
    guest_memory: &GuestMemory,
    saved_regions: &MemoryRangeTable,
    range: &PageRange,
) -> io::Result<()> {
    let page_size = get_page_size();
    let offset = range.offset;
    let end = offset
        .checked_add(range.length)
        .filter(|end| offset.is_multiple_of(page_size) && end.is_multiple_of(page_size))
        .ok_or_else(|| io::Error::other("a listed range is not aligned to pages"))?;
    let mut region_start = 0;
    for region in saved_regions.ranges() {
        let region_end = region_start + region.length;
        let mut start = offset.max(region_start);
        while start < end.min(region_end) {
            let piece_len = (end.min(region_end) - start).min(PIECE_BYTES);
            let gpa = region.gpa + (start - region_start);
            let host_addr = guest_memory
                .get_host_address(GuestAddress(gpa))
                .map_err(io::Error::other)? as usize;
            pieces.push(Piece {
                gpa,
                host_addr,
                len: piece_len,
                written: range.written,
                populated: AtomicBool::new(false),
            });
            start += piece_len;
        }
        region_start = region_end;
    }
    if end > region_start {
        return Err(io::Error::other(
            "a listed range is outside of the memory file",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::num::NonZeroUsize;
    use std::os::fd::AsFd;

    use vm_memory::Bytes;
    use vm_memory::GuestAddressSpace as _;
    use vm_migration::protocol::MemoryRange;

    use super::*;
    use crate::memory_manager::do_mmap_cow_saved_regions;
    use crate::pagemap::PageMap;

    fn regions(ranges: &[(u64, u64)]) -> MemoryRangeTable {
        let mut table = MemoryRangeTable::default();
        for &(gpa, length) in ranges {
            table.push(MemoryRange { gpa, length });
        }
        table
    }

    #[test]
    fn populate_copies_only_the_pages_that_the_guest_writes() {
        let page = get_page_size();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("memory-ranges");
        fs::write(&path, vec![7u8; 8 * page as usize]).unwrap();
        let gm =
            vm_allocator::GuestMemory::from_ranges(&[(GuestAddress(1 << 30), 8 * page as usize)])
                .unwrap()
                .memory();
        // The file starts with the second half of the guest memory.
        let saved = regions(&[((1 << 30) + 4 * page, 4 * page), (1 << 30, 4 * page)]);
        do_mmap_cow_saved_regions(&*gm, &File::open(&path).unwrap(), &saved, false).unwrap();

        let list = format!(
            r#"{{"file_bytes":{},"ranges":[{{"offset":{},"length":{},"written":true}},{{"offset":0,"length":{page}}}]}}"#,
            8 * page,
            3 * page,
            2 * page
        );
        fs::write(directory.path().join(PAGE_LIST_FILENAME), list).unwrap();
        let pages = RestorePages::populate(directory.path(), 8 * page, &gm, &saved, false)
            .unwrap()
            .0
            .unwrap();
        assert_eq!(pages.bytes(true), 3 * page);

        let base = gm.get_host_address(GuestAddress(1 << 30)).unwrap() as u64;
        let pagemap = PageMap::open().unwrap();
        let private: Vec<u64> = (0..8)
            .filter(|index| {
                let ranges = pagemap
                    .private_ranges(base + index * page, page, 0)
                    .unwrap();
                !ranges.is_empty()
            })
            .collect();
        // Page 3 of the file is the last one of the guest, page 4 the first one.
        assert_eq!(private, vec![0, 7]);
        assert_eq!(gm.read_obj::<u8>(GuestAddress(1 << 30)).unwrap(), 7);
        assert_eq!(pages.pieces[0].gpa, (1 << 30) + 7 * page);
        assert_eq!(pages.pieces[1].gpa, 1 << 30);
        assert_eq!(pages.pieces[2].gpa, (1 << 30) + 4 * page);
    }

    #[test]
    fn packed_pages_replace_those_of_the_memory_file() {
        let page = get_page_size();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("memory-ranges");
        fs::write(&path, vec![7u8; 600 * page as usize]).unwrap();
        let gm = vm_allocator::GuestMemory::from_ranges(&[(GuestAddress(0), 600 * page as usize)])
            .unwrap()
            .memory();
        let saved = regions(&[(0, 600 * page)]);
        do_mmap_cow_saved_regions(&*gm, &File::open(&path).unwrap(), &saved, true).unwrap();

        // Every second page, from the end, and one large range. The guest writes to a
        // few of the pages, one after the other, and to a single one.
        let written = |index: usize| (20..25).contains(&index) || index == 50;
        let mut ranges: Vec<(u64, u64)> = (0..100).map(|i| (598 - 2 * i, 1)).collect();
        ranges.push((10, 300));
        let mut packed = Vec::new();
        let mut listed = Vec::new();
        for (index, (start, pages)) in ranges.iter().enumerate() {
            packed.extend(vec![index as u8 + 100; (pages * page) as usize]);
            listed.push(format!(
                r#"{{"offset":{},"length":{},"written":{}}}"#,
                start * page,
                pages * page,
                written(index)
            ));
        }
        let data = directory.path().join("data");
        fs::write(&data, &packed).unwrap();
        let list = format!(
            r#"{{"file_bytes":{},"ranges":[{}],"data":"data","small_reads":true}}"#,
            600 * page,
            listed.join(",")
        );
        fs::write(directory.path().join(PAGE_LIST_FILENAME), list).unwrap();
        let populate = || RestorePages::populate(directory.path(), 600 * page, &gm, &saved, true);
        let pages = populate().unwrap().0.unwrap();
        assert_eq!(pages.bytes(true), 400 * page);

        assert!(!has_huge_page_advice(&gm));

        let mut expected = vec![7u8; 600];
        let mut copied = Vec::new();
        for (index, (start, pages)) in ranges.iter().enumerate() {
            if written(index) {
                copied.push(*start);
            }
            expected[*start as usize..(start + pages) as usize].fill(index as u8 + 100);
        }
        let base = gm.get_host_address(GuestAddress(0)).unwrap() as u64;
        let pagemap = PageMap::open().unwrap();
        for index in 0..600 {
            let last = GuestAddress((index + 1) * page - 1);
            assert_eq!(gm.read_obj::<u8>(last).unwrap(), expected[index as usize]);
            // Only the pages that the guest writes to are copied before it runs.
            let private = pagemap
                .private_ranges(base + index * page, page, 0)
                .unwrap();
            assert_eq!(!private.is_empty(), copied.contains(&index), "page {index}");
        }
        // A write to another packed page copies it, so that a delta snapshot has it.
        gm.write_obj::<u8>(0xee, GuestAddress(10 * page)).unwrap();
        let private = pagemap.private_ranges(base + 10 * page, 300 * page, 0);
        assert_eq!(private.unwrap(), vec![0..page]);

        fs::write(&data, &packed[1..]).unwrap();
        populate().err().unwrap();
    }

    #[test]
    fn small_reads_do_not_need_packed_pages() {
        let page = get_page_size();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("memory-ranges");
        fs::write(&path, vec![7u8; 600 * page as usize]).unwrap();
        let gm = vm_allocator::GuestMemory::from_ranges(&[(GuestAddress(0), 600 * page as usize)])
            .unwrap()
            .memory();
        let saved = regions(&[(0, 600 * page)]);
        do_mmap_cow_saved_regions(&*gm, &File::open(&path).unwrap(), &saved, true).unwrap();
        let list = format!(
            r#"{{"file_bytes":{},"ranges":[{{"offset":0,"length":{page}}}],"small_reads":true}}"#,
            600 * page
        );
        fs::write(directory.path().join(PAGE_LIST_FILENAME), list).unwrap();
        let (pages, single_pages) =
            RestorePages::populate(directory.path(), 600 * page, &gm, &saved, true).unwrap();
        assert_eq!(pages.unwrap().bytes(true), page);
        assert!(!has_huge_page_advice(&gm));

        // Linux before 6.7 cannot do it for a file.
        if single_pages.is_none() {
            return;
        }
        // The first page can have brought some neighbors, but these are far from it.
        gm.read_obj::<u8>(GuestAddress(300 * page)).unwrap();
        gm.write_obj::<u8>(9, GuestAddress(400 * page)).unwrap();
        let base = gm.get_host_address(GuestAddress(0)).unwrap() as u64;
        let pagemap = File::open("/proc/self/pagemap").unwrap();
        let mapped: Vec<u64> = (200..600)
            .filter(|index| {
                let mut entry = [0u8; 8];
                pagemap
                    .read_exact_at(&mut entry, (base / page + index) * 8)
                    .unwrap();
                u64::from_ne_bytes(entry) >> 63 == 1
            })
            .collect();
        assert_eq!(mapped, vec![300, 400]);
    }

    // "hg" is how smaps shows MADV_HUGEPAGE.
    fn has_huge_page_advice(guest_memory: &GuestMemory) -> bool {
        let base = guest_memory.get_host_address(GuestAddress(0)).unwrap() as usize;
        let smaps = fs::read_to_string("/proc/self/smaps").unwrap();
        let mapping = smaps.split_once(&format!("\n{base:x}-")).unwrap().1;
        let flags = mapping.lines().find(|line| line.starts_with("VmFlags:"));
        flags.unwrap().contains(" hg")
    }

    #[test]
    fn a_list_of_another_file_is_not_used() {
        let page = get_page_size();
        let gm = vm_allocator::GuestMemory::from_ranges(&[(GuestAddress(0), 2 * page as usize)])
            .unwrap()
            .memory();
        let saved = regions(&[(0, 2 * page)]);
        let directory = tempfile::tempdir().unwrap();
        let load = || RestorePages::load(directory.path(), 2 * page, &gm, &saved);
        assert_eq!(load().err().unwrap().kind(), io::ErrorKind::NotFound);
        for (bytes, offset, len) in [
            (3 * page, 0, page),
            (2 * page, page, 2 * page),
            (2 * page, 1, page),
            (2 * page, page, u64::MAX),
        ] {
            let list = format!(
                r#"{{"file_bytes":{bytes},"ranges":[{{"offset":{offset},"length":{len}}}]}}"#
            );
            fs::write(directory.path().join(PAGE_LIST_FILENAME), list).unwrap();
            load().err().unwrap();
        }
        let list = format!(r#"{{"file_bytes":{},"ranges":[],"record":true}}"#, 2 * page);
        fs::write(directory.path().join(PAGE_LIST_FILENAME), list).unwrap();
        let (pages, list) = load().unwrap();
        assert!(list.record);
        assert_eq!(pages.bytes(false), 2 * page);
    }

    #[test]
    fn packed_pages_are_there_before_an_on_demand_restore_serves_any() {
        let page = get_page_size();
        let pages = 1024;
        let Ok(fd) = uffd::create(0) else {
            println!("SKIPPED: this host has no userfaultfd");
            return;
        };
        let gm =
            vm_allocator::GuestMemory::from_ranges(&[(GuestAddress(0), (pages * page) as usize)])
                .unwrap()
                .memory();
        let base = gm.get_host_address(GuestAddress(0)).unwrap() as u64;
        // The file has the second half of the memory first.
        let half = pages / 2 * page;
        let ranges = [(base + half, 0), (base, half)].map(|(host_addr, source_offset)| UffdRange {
            host_addr,
            length: half,
            source_offset,
            page_size: page,
        });
        for range in &ranges {
            uffd::register(fd.as_fd(), range.host_addr, range.length, false).unwrap();
        }
        let uffd = Uffd::new(fd, ranges.into(), [].into()).unwrap();

        // Single pages, and one range over the end of the first half of the file.
        let mut listed = vec![(3, 1), (pages - 1, 1), (5, 1), (100, 600)];
        listed.extend((0..40).map(|i| (10 + 2 * i, 1)));
        let directory = tempfile::tempdir().unwrap();
        let content = |file_page: u64| (file_page % 251) as u8 + 1;
        let mut packed = Vec::new();
        for (start, len) in &listed {
            for file_page in *start..start + len {
                packed.extend(vec![content(file_page); page as usize]);
            }
        }
        fs::write(directory.path().join("data"), &packed).unwrap();
        let list: Vec<_> = listed
            .iter()
            .map(|(start, len)| format!(r#"{{"offset":{},"length":{}}}"#, start * page, len * page))
            .collect();
        let served = || -> Vec<AtomicBitmap> {
            let page_size = NonZeroUsize::new(page as usize).unwrap();
            (0..2)
                .map(|_| AtomicBitmap::new(half as usize, page_size))
                .collect()
        };
        let remaining = || AtomicU64::new(pages);
        assert_eq!(
            copy_packed_pages(directory.path(), &uffd, &served(), &remaining()).unwrap(),
            0
        );
        let write_list = |file_pages: u64| {
            let list = format!(
                r#"{{"file_bytes":{},"ranges":[{}],"data":"data"}}"#,
                file_pages * page,
                list.join(",")
            );
            fs::write(directory.path().join(PAGE_LIST_FILENAME), list).unwrap();
        };
        write_list(pages + 1);
        copy_packed_pages(directory.path(), &uffd, &served(), &remaining()).unwrap_err();

        write_list(pages);
        // A hole of the memory file that the list has too counts only once.
        let bitmaps = served();
        let left = remaining();
        bitmaps[0].set_bit(5);
        left.fetch_sub(1, Ordering::Relaxed);
        assert_eq!(
            copy_packed_pages(directory.path(), &uffd, &bitmaps, &left).unwrap(),
            packed.len() as u64
        );
        assert_eq!(
            left.into_inner(),
            pages - listed.iter().map(|(_, len)| len).sum::<u64>()
        );
        for file_page in 0..pages {
            let is_listed = listed
                .iter()
                .any(|(start, len)| (*start..start + len).contains(&file_page));
            let (range, index) = ((file_page * page / half) as usize, file_page % (pages / 2));
            assert_eq!(bitmaps[range].is_bit_set(index as usize), is_listed);
            let addr = uffd.ranges()[range].page_addr(index);
            // Nothing may be there beside the listed pages: it would never be loaded.
            assert_eq!(
                uffd::page_present(addr).unwrap(),
                is_listed,
                "page {file_page}"
            );
            if is_listed {
                let gpa = GuestAddress(addr - base + page - 1);
                assert_eq!(gm.read_obj::<u8>(gpa).unwrap(), content(file_page));
            }
        }
    }
}
