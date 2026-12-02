//! Parallel ZIP writer / verifier for large in-memory artifacts (the merged PnL panel).
//!
//! The data is cut into pieces that are compressed independently on several threads.  Every piece ends
//! with an empty stored block, which leaves the output on a byte boundary, so the pieces concatenate into
//! one ordinary DEFLATE stream (the technique `pigz` uses).  The result is a standard single-entry ZIP
//! archive (ZIP64 when needed) that any unzip tool, Python's `zipfile` and `zip::extract_entry` read.
//!
//! Because the piece boundaries are known, the archive can also be *verified* in parallel: each piece is
//! read back from disk, decompressed and its CRC-32 compared with the CRC of the source bytes.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

use crate::zip::{crc32_update, list_entries, Deflater, Inflater};

/// Uncompressed bytes per independently compressed piece.
const PIECE: usize = 1 << 20;
/// A DEFLATE stream terminator on a byte boundary: final, empty stored block.
const FINAL_BLOCK: [u8; 5] = [0x01, 0x00, 0x00, 0xFF, 0xFF];

// ---------------------------------------------------------------------------------------------
// crc32_combine (zlib): CRC of A||B from crc(A), crc(B) and len(B)
// ---------------------------------------------------------------------------------------------
fn gf2_matrix_times(mat: &[u32; 32], mut vec: u32) -> u32 {
    let mut sum = 0u32;
    let mut i = 0;
    while vec != 0 {
        if vec & 1 != 0 {
            sum ^= mat[i];
        }
        vec >>= 1;
        i += 1;
    }
    sum
}

fn gf2_matrix_square(square: &mut [u32; 32], mat: &[u32; 32]) {
    for n in 0..32 {
        square[n] = gf2_matrix_times(mat, mat[n]);
    }
}

pub fn crc32_combine(mut crc1: u32, crc2: u32, mut len2: u64) -> u32 {
    if len2 == 0 {
        return crc1;
    }
    let mut even = [0u32; 32]; // even-power-of-two zeros operator
    let mut odd = [0u32; 32]; // odd-power-of-two zeros operator
    odd[0] = 0xEDB8_8320; // CRC-32 polynomial
    let mut row = 1u32;
    for item in odd.iter_mut().skip(1) {
        *item = row;
        row <<= 1;
    }
    gf2_matrix_square(&mut even, &odd); // two zero bits
    gf2_matrix_square(&mut odd, &even); // four zero bits
    loop {
        gf2_matrix_square(&mut even, &odd); // first pass: one zero byte
        if len2 & 1 != 0 {
            crc1 = gf2_matrix_times(&even, crc1);
        }
        len2 >>= 1;
        if len2 == 0 {
            break;
        }
        gf2_matrix_square(&mut odd, &even);
        if len2 & 1 != 0 {
            crc1 = gf2_matrix_times(&odd, crc1);
        }
        len2 >>= 1;
        if len2 == 0 {
            break;
        }
    }
    crc1 ^ crc2
}

// ---------------------------------------------------------------------------------------------
// writer
// ---------------------------------------------------------------------------------------------
#[derive(Clone, Copy, Debug)]
pub struct PieceInfo {
    /// offset of the compressed piece inside the archive file
    pub offset: u64,
    pub clen: u64,
    pub ulen: u64,
    pub crc: u32,
}

#[derive(Clone, Debug, Default)]
pub struct ZipLayout {
    pub pieces: Vec<PieceInfo>,
    pub usize_: u64,
    pub csize: u64,
    pub crc: u32,
}

struct Out<W: Write> {
    w: W,
    pos: u64,
    err: bool,
}

impl<W: Write> Out<W> {
    fn bytes(&mut self, b: &[u8]) {
        if !self.err && self.w.write_all(b).is_err() {
            self.err = true;
        }
        self.pos += b.len() as u64;
    }
    fn u16(&mut self, v: u16) {
        self.bytes(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
}

/// One piece: independent fixed-Huffman block(s) followed by a sync flush.
fn compress_piece(data: &[u8]) -> (Vec<u8>, u32) {
    let mut out: Vec<u8> = Vec::with_capacity(data.len() / 2 + 64);
    {
        let mut df = Deflater::new(|p: &[u8]| out.extend_from_slice(p));
        df.write(data, false);
        df.sync_flush();
    }
    (out, crc32_update(0, data))
}

/// Writes `parts` (concatenated, in order) as the single entry `entry_name` of a new archive.
pub fn write_zip_parallel(zip_path: &str, entry_name: &str, parts: &[&[u8]], threads: usize) -> Result<ZipLayout, String> {
    // the work list: (part, start, end), pieces never straddle two parts
    let mut pieces: Vec<(usize, usize, usize)> = Vec::new();
    let mut total: u64 = 0;
    for (pi, p) in parts.iter().enumerate() {
        total += p.len() as u64;
        let mut s = 0;
        while s < p.len() {
            let e = (s + PIECE).min(p.len());
            pieces.push((pi, s, e));
            s = e;
        }
    }
    let n = pieces.len();
    let z64 = total >= 3_500_000_000;
    let file = File::create(zip_path).map_err(|_| format!("cannot write {}", zip_path))?;
    let mut o = Out { w: BufWriter::with_capacity(4 << 20, file), pos: 0, err: false };
    let ver: u16 = if z64 { 45 } else { 20 };
    let flags: u16 = 0x0008; // sizes/crc follow in a data descriptor
    let name = entry_name.as_bytes();
    // local header
    o.u32(0x04034b50);
    o.u16(ver);
    o.u16(flags);
    o.u16(8);
    o.u16(0);
    o.u16(0x21); // time 00:00:00, date 1980-01-01
    o.u32(0);
    o.u32(if z64 { 0xFFFF_FFFF } else { 0 });
    o.u32(if z64 { 0xFFFF_FFFF } else { 0 });
    o.u16(name.len() as u16);
    o.u16(if z64 { 20 } else { 0 });
    o.bytes(name);
    if z64 {
        o.u16(1);
        o.u16(16);
        o.u64(0);
        o.u64(0);
    }
    let data_start = o.pos;

    // workers compress pieces; this thread writes them in order.  Workers may run at most `window`
    // pieces ahead of the writer, which bounds the memory held in finished-but-unwritten pieces.
    let mut layout = ZipLayout { pieces: Vec::with_capacity(n), usize_: total, ..ZipLayout::default() };
    let nt = threads.max(1).min(n.max(1));
    let window = nt * 4;
    struct Shared {
        done: BTreeMap<usize, (Vec<u8>, u32)>,
        next_write: usize,
    }
    let shared = Mutex::new(Shared { done: BTreeMap::new(), next_write: 0 });
    let ready = Condvar::new(); // a finished piece was added
    let room = Condvar::new(); // the writer advanced
    let next = AtomicUsize::new(0);
    let abort = AtomicBool::new(false);
    let mut crc = 0u32;
    std::thread::scope(|scope| {
        for _ in 0..nt {
            scope.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= n {
                    return;
                }
                {
                    let mut g = shared.lock().unwrap();
                    while k >= g.next_write + window && !abort.load(Ordering::Relaxed) {
                        g = room.wait(g).unwrap();
                    }
                }
                if abort.load(Ordering::Relaxed) {
                    return;
                }
                let (pi, s, e) = pieces[k];
                let res = compress_piece(&parts[pi][s..e]);
                shared.lock().unwrap().done.insert(k, res);
                ready.notify_one();
            });
        }
        for k in 0..n {
            let (buf, piece_crc) = {
                let mut g = shared.lock().unwrap();
                loop {
                    if let Some(v) = g.done.remove(&k) {
                        g.next_write = k + 1;
                        break v;
                    }
                    g = ready.wait(g).unwrap();
                }
            };
            room.notify_all();
            let (_, s, e) = pieces[k];
            let ulen = (e - s) as u64;
            layout.pieces.push(PieceInfo { offset: o.pos, clen: buf.len() as u64, ulen, crc: piece_crc });
            o.bytes(&buf);
            crc = crc32_combine(crc, piece_crc, ulen);
            if o.err {
                abort.store(true, Ordering::Relaxed);
                room.notify_all();
                break;
            }
        }
    });
    if o.err {
        return Err(format!("write failed: {}", zip_path));
    }
    o.bytes(&FINAL_BLOCK);
    let csize = o.pos - data_start;
    layout.csize = csize;
    layout.crc = crc;

    // data descriptor
    o.u32(0x08074b50);
    o.u32(crc);
    if z64 {
        o.u64(csize);
        o.u64(total);
    } else {
        o.u32(csize as u32);
        o.u32(total as u32);
    }
    // central directory
    let cd_start = o.pos;
    o.u32(0x02014b50);
    o.u16(ver);
    o.u16(ver);
    o.u16(flags);
    o.u16(8);
    o.u16(0);
    o.u16(0x21);
    o.u32(crc);
    o.u32(if z64 { 0xFFFF_FFFF } else { csize as u32 });
    o.u32(if z64 { 0xFFFF_FFFF } else { total as u32 });
    o.u16(name.len() as u16);
    o.u16(if z64 { 20 } else { 0 });
    o.u16(0);
    o.u16(0);
    o.u16(0);
    o.u32(0);
    o.u32(0);
    o.bytes(name);
    if z64 {
        o.u16(1);
        o.u16(16);
        o.u64(total);
        o.u64(csize);
    }
    let cd_size = o.pos - cd_start;
    if z64 {
        let z64_eocd = o.pos;
        o.u32(0x06064b50);
        o.u64(44);
        o.u16(45);
        o.u16(45);
        o.u32(0);
        o.u32(0);
        o.u64(1);
        o.u64(1);
        o.u64(cd_size);
        o.u64(cd_start);
        o.u32(0x07064b50);
        o.u32(0);
        o.u64(z64_eocd);
        o.u32(1);
    }
    o.u32(0x06054b50);
    o.u16(0);
    o.u16(0);
    o.u16(1);
    o.u16(1);
    o.u32(if z64 { 0xFFFF_FFFF } else { cd_size as u32 });
    o.u32(if z64 { 0xFFFF_FFFF } else { cd_start as u32 });
    o.u16(0);
    if o.err || o.w.flush().is_err() {
        return Err(format!("write failed: {}", zip_path));
    }
    Ok(layout)
}

// ---------------------------------------------------------------------------------------------
// verifier
// ---------------------------------------------------------------------------------------------
/// Reads the archive back from disk and checks it against what was written: the central directory
/// (one entry, sizes, CRC), every compressed piece (decompressed size and CRC-32 of the content) and the
/// stream terminator.  Equivalent to a full sequential extraction with CRC check, but parallel.
pub fn verify_zip_parallel(zip_path: &str, layout: &ZipLayout, threads: usize) -> Result<(), String> {
    let entries = list_entries(zip_path)?;
    if entries.len() != 1 {
        return Err("archive verify failed: entry count".to_string());
    }
    let en = &entries[0];
    if en.usize_ != layout.usize_ || en.csize != layout.csize || en.crc != layout.crc || en.method != 8 {
        return Err("archive verify failed: size mismatch".to_string());
    }
    let n = layout.pieces.len();
    let next = AtomicUsize::new(0);
    let nt = threads.max(1).min(n.max(1));
    let check = || -> Result<(), String> {
        let mut f = File::open(zip_path).map_err(|_| format!("cannot open {}", zip_path))?;
        let mut buf: Vec<u8> = Vec::new();
        loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k >= n {
                return Ok(());
            }
            let p = layout.pieces[k];
            buf.resize(p.clen as usize, 0);
            f.seek(SeekFrom::Start(p.offset)).map_err(|e| e.to_string())?;
            f.read_exact(&mut buf).map_err(|_| "archive verify failed: short read".to_string())?;
            let mut rp = 0usize;
            let mut crc = 0u32;
            let mut total = 0u64;
            {
                let src = &buf;
                let mut inf = Inflater::new(
                    |dst: &mut [u8]| {
                        let take = dst.len().min(src.len() - rp);
                        dst[..take].copy_from_slice(&src[rp..rp + take]);
                        rp += take;
                        take
                    },
                    |out: &[u8]| {
                        crc = crc32_update(crc, out);
                        total += out.len() as u64;
                    },
                );
                inf.run_segment()?;
            }
            if total != p.ulen || crc != p.crc {
                return Err("archive verify failed".to_string());
            }
        }
    };
    let results: Vec<Result<(), String>> = if nt == 1 {
        vec![check()]
    } else {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..nt).map(|_| scope.spawn(check)).collect();
            handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("archive verify failed: worker panicked".to_string()))).collect()
        })
    };
    for r in results {
        r?;
    }
    // the pieces must be contiguous and followed by the terminator, which ends the entry's data
    let mut end = layout.pieces.first().map(|p| p.offset).unwrap_or(0);
    for p in &layout.pieces {
        if p.offset != end {
            return Err("archive verify failed: layout".to_string());
        }
        end += p.clen;
    }
    if n > 0 {
        let mut f = File::open(zip_path).map_err(|_| format!("cannot open {}", zip_path))?;
        let mut t = [0u8; 5];
        f.seek(SeekFrom::Start(end)).map_err(|e| e.to_string())?;
        f.read_exact(&mut t).map_err(|_| "archive verify failed: short read".to_string())?;
        if t != FINAL_BLOCK {
            return Err("archive verify failed: terminator".to_string());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zip::{extract_entry, list_entries};

    #[test]
    fn crc_combine_matches_direct() {
        let a: Vec<u8> = (0..100_000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        for split in [0usize, 1, 7, 4096, 65_537, 99_999, 100_000] {
            let (x, y) = a.split_at(split);
            assert_eq!(crc32_combine(crc32_update(0, x), crc32_update(0, y), y.len() as u64), crc32_update(0, &a));
        }
    }

    #[test]
    fn parallel_zip_round_trip() {
        let dir = std::env::temp_dir().join(format!("dualma_pzip_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.zip").to_string_lossy().into_owned();
        // three parts of different character, several MiB so that many pieces and threads are involved
        let mut x = 99u32;
        let noise: Vec<u8> = (0..3_300_000).map(|_| { x = x.wrapping_mul(1664525).wrapping_add(1013904223); (x >> 24) as u8 }).collect();
        let zeros = vec![0u8; 2_500_001];
        let text: Vec<u8> = b"dual moving average cross, ".iter().cycle().take(1_234_567).copied().collect();
        let parts: Vec<&[u8]> = vec![&text[..128], &noise, &zeros, &text, &[]];
        let layout = write_zip_parallel(&path, "panel.npy", &parts, 4).unwrap();
        verify_zip_parallel(&path, &layout, 4).unwrap();
        // an ordinary sequential reader must see the same bytes
        let entries = list_entries(&path).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].name, "panel.npy");
        let mut back: Vec<u8> = Vec::new();
        extract_entry(&path, &entries[0], |p| back.extend_from_slice(p)).unwrap();
        let expect: Vec<u8> = parts.concat();
        assert!(back == expect);
        // corruption is detected
        let mut bytes = std::fs::read(&path).unwrap();
        let mid = (layout.pieces[3].offset + layout.pieces[3].clen / 2) as usize;
        bytes[mid] ^= 0x40;
        std::fs::write(&path, &bytes).unwrap();
        assert!(verify_zip_parallel(&path, &layout, 4).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
