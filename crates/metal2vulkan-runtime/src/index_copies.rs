//! Indices in host memory that several draws of a segment read, read from a copy in device memory.
//!
//! On a device without unified memory a Shared buffer lies in host memory. A shader's loads of it
//! are many at once, but the fixed-function index fetch of a draw waits for the bus before its
//! first vertex, so each draw of a few indices costs the GPU that wait (0.5 us against 0.03 us
//! from device memory, on a GeForce RTX 4060). A frame that draws one mesh some thousand times
//! waits as often, for the same bytes.
//!
//! So the second draw of a segment that reads the same range of a Shared buffer's bytes as its
//! indices has them copied into device memory, and it and each later draw of the range read the
//! copy. The copy goes ahead of the segment's commands, with the copies between buffers that go
//! there ([`Segment::ahead`](crate::command::Segment::ahead), `crate::joined`): behind every
//! command submitted before the segment, whose writes it so reads, and behind the program's own
//! writes, which Metal has made before the commit. What it does not see is a write by an earlier
//! command of the same segment, so a draw takes a copy only where every command before it in the
//! segment is known to have written none of the bytes ([`Uses::unwritten`]
//! (crate::joined::Uses::unwritten)); any other reads the buffer itself, as every draw does on a
//! device with unified memory.
//!
//! A range one draw reads is never copied, so the bus carries no byte more than without the copies.
//! A segment looks at [`RANGES`] ranges and copies [`BYTES`] at most; its copies lie in Private
//! blocks its command buffer keeps until it retires.

use crate::blit::{CopyRun, Reach};
use crate::buffer::{Buffer, BufferObject};
use crate::command::Building;
use crate::counters::{Metric, Site};
use crate::error::Error;
use crate::kept::AddressHasher;
use crate::memory::{Block, MemoryClass};
use ash::vk;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::Arc;

/// The most ranges of indices a segment tells apart: a draw of one past them reads its buffer.
const RANGES: usize = 1024;

/// The most bytes of indices a segment copies.
const BYTES: u64 = 16 << 20;

/// The bytes of a block that holds copies, where no copy asks for more.
const BLOCK: u64 = 64 << 10;

/// Where a copy starts in its block: at a multiple of this, which each index size divides.
const ALIGNED: u64 = 16;

/// A place indices are read from: a buffer and the offset there.
type Place = (vk::Buffer, u64);

/// The range of indices a draw reads: its place, and its bytes.
type Range = (Place, u64);

/// What a segment knows of a range of indices.
#[derive(Clone, Copy)]
enum Known {
    /// One draw read it.
    Once,
    /// A copy holds it, which held its bytes as the segment's command buffer had been taken so
    /// many times ([`Uses::taken`](crate::joined::Uses::taken)).
    Copied(Place, u64),
    /// Its draws read the buffer: a command wrote the bytes, or no room is left for a copy.
    Stays,
}

/// The indices the current segment's draws read, and the copies of them.
#[derive(Default)]
pub(crate) struct IndexCopies {
    known: HashMap<u64, Vec<(Range, Known)>, BuildHasherDefault<AddressHasher>>,
    /// The ranges in `known`.
    ranges: usize,
    /// The range the last draw read from its copy, where that is, and the takings then.
    last: Option<(Range, Place, u64)>,
    /// The block the next copy goes into, and its bytes taken.
    block: Option<(Arc<Block>, u64)>,
    /// The bytes copied.
    copied: u64,
}

impl IndexCopies {
    /// The segment ends: the next one's copies go ahead of that one. The block goes on, behind
    /// the copies there.
    pub(crate) fn clear(&mut self) {
        if self.ranges > 0 {
            self.known.clear();
            self.ranges = 0;
        }
        self.last = None;
        self.copied = 0;
    }

    fn at(&mut self, range: Range) -> Option<&mut Known> {
        let held = self.known.get_mut(&range.0 .1)?;
        (held.iter_mut()).find_map(|(held, known)| (*held == range).then_some(known))
    }
}

impl Building {
    /// Where a draw reads the `bytes` bytes of indices it finds at `place` of `buffer`: there, or
    /// in the segment's copy of them, recorded now where this is the second draw to read them.
    /// `listed` is the takings of the segment's command buffer by which every command before the
    /// draw is accounted for ([`Uses`](crate::joined::Uses)), the draw's encoder having written
    /// no memory; `None` where one is not.
    ///
    /// The command buffer keeps `buffer`, and the device has no unified memory.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer of the copies cannot begin.
    #[inline]
    pub(crate) fn index_near(
        &mut self,
        buffer: &Buffer,
        place: Place,
        bytes: u64,
        listed: Option<u64>,
    ) -> Result<Place, Error> {
        let taken = self.uses().0.taken();
        if listed != Some(taken) || !buffer.is_shared() {
            return Ok(place);
        }
        match self.index_copies.last {
            Some((range, copy, at)) if range == (place, bytes) && at == taken => Ok(copy),
            _ => self.index_found(buffer, (place, bytes), taken),
        }
    }

    /// [`index_near`](Self::index_near) for another range than the last draw's.
    #[inline(never)]
    fn index_found(&mut self, buffer: &Buffer, range: Range, taken: u64) -> Result<Place, Error> {
        let place = range.0;
        let copies = &mut self.index_copies;
        let known = match copies.at(range) {
            Some(known) => *known,
            None => {
                if copies.ranges < RANGES {
                    copies.ranges += 1;
                    (copies.known.entry(place.1).or_default()).push((range, Known::Once));
                }
                return Ok(place);
            }
        };
        let found = match known {
            Known::Stays => return Ok(place),
            Known::Copied(copy, at) if at == taken => Some(copy),
            // Another encoder's commands came since.
            Known::Copied(copy, _) => self.index_unwritten(range).then_some(copy),
            Known::Once => self.index_copied(buffer, range)?,
        };
        let copies = &mut self.index_copies;
        let known = match found {
            Some(copy) => Known::Copied(copy, taken),
            None => Known::Stays,
        };
        if let Some(held) = copies.at(range) {
            *held = known;
        }
        copies.last = found.map(|copy| (range, copy, taken));
        Ok(found.unwrap_or(place))
    }

    /// Whether no command of the segment wrote the bytes of `range`, every one accounted for.
    fn index_unwritten(&mut self, ((buffer, start), bytes): Range) -> bool {
        if self.writes_past_kept() {
            return false;
        }
        let (uses, kept) = self.uses();
        uses.unwritten(kept, (buffer, start, start + bytes))
    }

    /// Records the copy of `range`, bytes of `source`, ahead of the segment's commands: where it
    /// is; `None` where the draws read the buffer itself.
    fn index_copied(&mut self, source: &Buffer, range: Range) -> Result<Option<Place>, Error> {
        let ((from, start), bytes) = range;
        let goes = bytes <= BYTES - self.index_copies.copied
            && !self.opens_command_buffer()
            // A heap's texture over its bytes may owe moves, whose place among the segments is
            // their own (`crate::alias`).
            && !(source.object().placement()).is_some_and(|place| place.linked())
            && self.index_unwritten(range);
        if !goes {
            return Ok(None);
        }
        let Some((to, at)) = self.index_room(bytes) else {
            return Ok(None);
        };
        let reach = |buffer, start, written| Reach {
            buffer,
            start,
            end: start + bytes,
            written,
        };
        let command = self.copy_ahead([reach(from, start, false), reach(to, at, true)])?;
        let region = vk::BufferCopy::default()
            .src_offset(start)
            .dst_offset(at)
            .size(bytes);
        let core = Arc::clone(self.device.core());
        // SAFETY: the command buffer is recording outside any rendering; the source's bytes lie in
        // `source`, which the caller's draw had the recording keep, and the copy's in a block it
        // keeps, both until it retires, and no other copy writes those.
        unsafe { (core.device).cmd_copy_buffer(command, from, to, &[region]) };
        self.index_copies.copied += bytes;
        self.count(Metric::IndexCopies);
        self.count_by(Metric::IndexCopyBytes, bytes);
        Ok(Some((to, at)))
    }

    /// Room for `bytes` of indices in a block the command buffer keeps; `None` where the device
    /// has no memory for one.
    fn index_room(&mut self, bytes: u64) -> Option<Place> {
        let held = (self.index_copies.block.as_mut())
            .filter(|(block, used)| block.memory.len - used >= bytes);
        let (block, used) = match held {
            Some(held) => held,
            None => {
                let core = Arc::clone(self.device.core());
                let len = bytes.max(BLOCK);
                let memory =
                    (core.take_memory(MemoryClass::Private, len, Site::PrivateTake)).ok()?;
                let block = Arc::new(Block::new(memory, core));
                self.keep_block(&block);
                self.index_copies.block.insert((block, 0))
            }
        };
        let (buffer, base) = block.memory.range(0);
        let at = base + *used;
        *used = (*used + bytes)
            .next_multiple_of(ALIGNED)
            .min(block.memory.len);
        Some((buffer, at))
    }

    /// The command buffer that goes ahead of the current segment's, for a copy that reaches
    /// `sides`, ordered behind those there it meets.
    ///
    /// Err: [`Error::Vulkan`] where that command buffer cannot begin.
    pub(crate) fn copy_ahead(&mut self, sides: [Reach; 2]) -> Result<vk::CommandBuffer, Error> {
        if let Some(run) = &mut self.ahead {
            let command = run.command;
            if !run.takes(sides) {
                // It meets a copy there, or is one range too many: behind them all.
                *run = CopyRun::of(command, sides);
                let core = Arc::clone(self.device.core());
                crate::joined::copies_between(&core.device, command);
                self.count(Metric::BlitBarriers);
            }
            return Ok(command);
        }
        let command = self.begin_ahead()?;
        self.ahead = Some(CopyRun::of(command, sides));
        Ok(command)
    }
}
