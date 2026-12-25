// Copyright © 2026 Contributors to the Cloud Hypervisor project
//
// SPDX-License-Identifier: Apache-2.0
//

//! Maps the pages that the guest needs first before a copy-on-write restore
//! hands it control, because each one costs a VM exit and a host page fault
//! otherwise. An optional file beside the memory file lists them. All of this
//! is an optimization: the guest faults in whatever is not mapped here.

use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};
use std::{io, thread};

use log::{info, warn};
use serde::Deserialize;
use vm_allocator::page_size::get_page_size;
use vm_memory::{GuestAddress, GuestMemoryBackend as _};
use vm_migration::protocol::MemoryRangeTable;

use crate::GuestMemory;
use crate::cpu::Vcpu;

pub(crate) const PAGE_LIST_FILENAME: &str = "memory-pages";

const MAX_LIST_BYTES: u64 = 16 << 20;
// Small enough that a slow disk cannot hold up the guest for long.
const PIECE_BYTES: u64 = 1 << 20;
// Pages that are not in the page cache wait for the disk. The guest does not
// need all of them at once, so it starts after this time at the latest.
const TIME_LIMIT: Duration = Duration::from_millis(100);
// Covers the first answer of the guest and some seconds after it.
const RECORD_TIME: Duration = Duration::from_secs(20);
const MAX_THREADS: usize = 4;

// The pages of a memory file in the order in which the guest needs them.
#[derive(Deserialize)]
struct PageList {
    file_bytes: u64,
    ranges: Vec<PageRange>,
    // The used pages of this restore become the list of later ones.
    #[serde(default)]
    record: bool,
}

#[derive(Deserialize)]
struct PageRange {
    offset: u64,
    length: u64,
    // The guest writes to these pages.
    #[serde(default)]
    written: bool,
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
    pub(crate) fn populate(
        directory: &Path,
        file_bytes: u64,
        guest_memory: &GuestMemory,
        saved_regions: &MemoryRangeTable,
    ) -> Option<Arc<Self>> {
        let started = Instant::now();
        let (pages, record) = match Self::load(directory, file_bytes, guest_memory, saved_regions) {
            Ok(loaded) => loaded,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return None,
            Err(e) => {
                warn!("Restore (mode=copyonwrite): cannot use the page list: {e}");
                return None;
            }
        };
        if record {
            pages.map_single_pages();
            return None;
        }
        let pages = Arc::new(pages);
        let (done, finished) = mpsc::channel::<()>();
        let threads = thread::available_parallelism().map_or(1, |n| n.get().min(MAX_THREADS));
        for _ in 0..threads {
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
        info!(
            "Restore (mode=copyonwrite): mapped {} of {} listed bytes in {:?}",
            pages.bytes(true),
            pages.bytes(false),
            started.elapsed()
        );
        Some(pages)
    }

    // Without readahead only the pages that the guest uses get mapped, so that
    // the list made from them is short. Readahead returns
    // once the list must be complete.
    fn map_single_pages(self) {
        self.advise(libc::MADV_RANDOM);
        let _ = thread::Builder::new()
            .name("restore_pages".to_string())
            .spawn(move || {
                thread::sleep(RECORD_TIME);
                self.advise(libc::MADV_NORMAL);
            });
    }

    fn advise(&self, advice: libc::c_int) {
        for piece in &self.pieces {
            piece.advise(advice);
        }
    }

    fn load(
        directory: &Path,
        file_bytes: u64,
        guest_memory: &GuestMemory,
        saved_regions: &MemoryRangeTable,
    ) -> io::Result<(Self, bool)> {
        let file = File::open(directory.join(PAGE_LIST_FILENAME))?;
        if file.metadata()?.len() > MAX_LIST_BYTES {
            return Err(io::Error::other("the list is too large"));
        }
        let list: PageList = serde_json::from_reader(io::BufReader::new(file))?;
        if list.file_bytes != file_bytes {
            return Err(io::Error::other("the list is for another memory file"));
        }
        let mut pieces = Vec::with_capacity(list.ranges.len());
        for range in list.ranges {
            push_pieces(&mut pieces, guest_memory, saved_regions, &range)?;
        }
        if list.record {
            let whole = PageRange {
                offset: 0,
                length: file_bytes,
                written: false,
            };
            pieces.clear();
            push_pieces(&mut pieces, guest_memory, saved_regions, &whole)?;
        }
        let pages = Self {
            pieces,
            next: AtomicUsize::new(0),
            _guest_memory: guest_memory.clone(),
        };
        Ok((pages, list.record))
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

impl Piece {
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

    use vm_memory::Bytes;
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
        let gm = GuestMemory::from_ranges(&[(GuestAddress(1 << 30), 8 * page as usize)]).unwrap();
        // The file starts with the second half of the guest memory.
        let saved = regions(&[((1 << 30) + 4 * page, 4 * page), (1 << 30, 4 * page)]);
        do_mmap_cow_saved_regions(&gm, &File::open(&path).unwrap(), &saved, false).unwrap();

        let list = format!(
            r#"{{"file_bytes":{},"ranges":[{{"offset":{},"length":{},"written":true}},{{"offset":0,"length":{page}}}]}}"#,
            8 * page,
            3 * page,
            2 * page
        );
        fs::write(directory.path().join(PAGE_LIST_FILENAME), list).unwrap();
        let pages = RestorePages::populate(directory.path(), 8 * page, &gm, &saved).unwrap();
        assert_eq!(pages.bytes(true), 3 * page);

        let base = gm.get_host_address(GuestAddress(1 << 30)).unwrap() as u64;
        let pagemap = PageMap::open().unwrap();
        let private: Vec<u64> = (0..8)
            .filter(|index| {
                let ranges = pagemap.private_ranges(base + index * page, page).unwrap();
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
    fn a_list_of_another_file_is_not_used() {
        let page = get_page_size();
        let gm = GuestMemory::from_ranges(&[(GuestAddress(0), 2 * page as usize)]).unwrap();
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
        let (pages, record) = load().unwrap();
        assert!(record);
        assert_eq!(pages.bytes(false), 2 * page);
    }
}
