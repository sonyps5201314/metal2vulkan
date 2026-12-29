//! Indices of a Shared buffer read from a copy in device memory (`crate::index_copies`), under a
//! device cfg on every device of the cfg's kind, in both forms of one with unified memory: its own,
//! which copies none, and the two-copy view, which copies as a device with memory of its own does.
//!
//! Each draw is a triangle over one texel of a target, of three indices that every draw of a case
//! shares; `baseVertex` picks the texel. The indices are the first three of a cell's vertices, in
//! one colour, or the next three, in the other, so a texel tells which bytes its draw read. The
//! cases change them where a copy must not be read past the change, and compare every texel.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device_in_both_forms, ran};
    use crate::tests::draw::on_device::{fixture, floats, library, stage, state, texels_of, write};
    use crate::{
        Buffer, ClearColor, ColorAttachmentDescriptor, CommandBuffer, CommandQueue, Device,
        FunctionDescriptor, HeapRange, IndexBuffer, IndexClass, IndexType, LoadAction, MemoryClass,
        PixelFormat, PrimitiveType, RenderCommandEncoder, RenderPassDescriptor,
        RenderPipelineDescriptor, RenderPipelineState, ScissorRect, StageSource, StorageMode,
        StoreAction, Texture, TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan::library::{FunctionConstantValue, FunctionConstantValues};
    use metal2vulkan::metal::{ColorWriteMask, DataType, VertexFormat};
    use metal2vulkan::pipeline::{
        VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
    };
    use metal2vulkan_devtools::fixtures_dir;

    /// The side of the target, and its texels, a cell each.
    const SIDE: u32 = 16;
    const CELLS: u32 = SIDE * SIDE;
    /// A cell's vertices: a triangle in the first colour, and one in the second.
    const VERTICES: u32 = 6;
    /// A triangle's indices, and the two triangles' in turn.
    const CORNERS: u32 = 3;
    const FIRST: [u32; 3] = [0, 1, 2];
    const SECOND: [u32; 3] = [3, 4, 5];

    /// What a texel shows: the clear, or the colour of the triangle over it.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Seen {
        Clear,
        First,
        Second,
    }

    fn shared(device: &Device, bytes: u64) -> Buffer {
        let block = (device.take_block(MemoryClass::Shared, bytes)).expect("a block");
        (device.new_buffer(block.id, 0, bytes, Some(0))).expect("a buffer")
    }

    /// The bytes of `indices` as `ty`.
    fn bytes_of(indices: &[u32], ty: IndexType) -> Vec<u8> {
        let of = |index: &u32| match ty {
            IndexType::UInt16 => (*index as u16).to_le_bytes().to_vec(),
            IndexType::UInt32 => index.to_le_bytes().to_vec(),
        };
        indices.iter().flat_map(of).collect()
    }

    fn size_of(ty: IndexType) -> u64 {
        match ty {
            IndexType::UInt16 => 2,
            IndexType::UInt32 => 4,
        }
    }

    /// The vertex and fragment functions of `fca_vertex_unread_attribute`: `{ position, colour }`
    /// vertices of 32 bytes from buffer 0, half the colour plus a quarter into the target.
    fn drawn() -> RenderPipelineDescriptor {
        let library = fixture("fca_vertex_unread_attribute");
        let constants = FunctionConstantValues::defaults()
            .with_index(0, FunctionConstantValue::new(DataType::Bool, [1]));
        let function = |name| {
            let mut f = FunctionDescriptor::new(library.function(name).expect("the function"));
            f.constants = constants.clone();
            f.specialized = true;
            StageSource::Function(f)
        };
        let mut d = RenderPipelineDescriptor::new(function("fca_vertex_unread_attribute"));
        d.fragment = Some(function("fca_fragment_unread_attribute"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        let mut vertex = VertexDescriptor::new();
        for a in 0..2 {
            let attribute = VertexAttributeDescriptor::new(VertexFormat::Float4, 16 * a, 0);
            vertex.attributes.insert(a, attribute);
        }
        (vertex.layouts).insert(0, VertexBufferLayoutDescriptor::new(Some(32)));
        d.vertex_descriptor = Some(vertex);
        d
    }

    struct Scene<'a> {
        name: &'a str,
        device: &'a Device,
        queue: CommandQueue,
        state: RenderPipelineState,
        color: Texture,
        vertices: Buffer,
    }

    impl<'a> Scene<'a> {
        fn new(name: &'a str, device: &'a Device) -> Scene<'a> {
            let mut records: Vec<f32> = Vec::new();
            for cell in 0..CELLS {
                let at = |n: u32| n as f32 * 2.0 / SIDE as f32 - 1.0;
                let ([x, y], texel) = ([at(cell % SIDE), -at(cell / SIDE)], 2.0 / SIDE as f32);
                // Over the centre of its texel and of no other.
                let side = 1.9 * texel;
                for colour in [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]] {
                    for [dx, dy] in [[0.0, 0.0], [side, 0.0], [0.0, side]] {
                        records.extend([x + dx, y - dy, 0.5, 1.0]);
                        records.extend(colour);
                    }
                }
            }
            let contents = floats(&records);
            let vertices = shared(device, contents.len() as u64);
            write(&vertices, &contents);
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
            d.usage = TextureUsage::RENDER_TARGET;
            d.storage_mode = StorageMode::Shared;
            Scene {
                name,
                device,
                queue: device.new_command_queue(16).expect("a queue"),
                state: state(name, device, &drawn()),
                color: device.new_texture_for_views(&d).expect("a target"),
                vertices,
            }
        }

        fn command_buffer(&self) -> CommandBuffer {
            self.queue.command_buffer().expect("a command buffer")
        }

        /// A Shared buffer of `indices`, behind 16 bytes no draw reads.
        fn indices(&self, indices: &[u32], ty: IndexType) -> Buffer {
            let mut contents = vec![0xff; 16];
            contents.extend(bytes_of(indices, ty));
            let buffer = shared(self.device, contents.len() as u64);
            write(&buffer, &contents);
            buffer
        }

        /// A render encoder on the target, cleared where `first`, else loaded.
        fn encoder(&self, cb: &CommandBuffer, first: bool) -> RenderCommandEncoder {
            let mut d = RenderPassDescriptor::default();
            let color = &mut d.color_attachments[0];
            color.texture = Some(self.color.clone());
            color.load_action = match first {
                true => LoadAction::Clear,
                false => LoadAction::Load,
            };
            color.store_action = StoreAction::Store;
            color.clear_color = ClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            };
            let mut encoder = cb.render_command_encoder(&d).expect("a render encoder");
            self.sets(&mut encoder);
            encoder
        }

        fn sets(&self, encoder: &mut RenderCommandEncoder) {
            (encoder.set_render_pipeline_state(&self.state)).expect("the state");
            (encoder.set_vertex_buffer(Some(&self.vertices), 0, 0)).expect("the vertices");
        }

        /// An encoder that draws each of `cells` with the triangle's indices at `at` of `buffer`.
        fn draws(
            &self,
            cb: &CommandBuffer,
            cells: std::ops::Range<u32>,
            (buffer, at, ty): (&Buffer, u64, IndexType),
        ) {
            let mut encoder = self.encoder(cb, cells.start == 0);
            for cell in cells {
                draw(&mut encoder, cell, (buffer, at, ty));
            }
            encoder.end_encoding();
        }

        /// A blit encoder of one copy between two buffers.
        fn copy(&self, cb: &CommandBuffer, from: &Buffer, to: &Buffer) {
            let mut encoder = cb.blit_command_encoder().expect("a blit encoder");
            (encoder.copy_from_buffer_to_buffer(from, 16, to, 16, to.length() - 16))
                .expect("a copy");
            encoder.end_encoding();
        }

        /// The copies of indices so far, and their bytes.
        fn copies(&self) -> [u64; 2] {
            let metrics = self.device.counters().metrics();
            [metrics.index_copies, metrics.index_copy_bytes]
        }

        /// Runs `cb` and holds each texel, and the copies since `before`: `copies` and their bytes
        /// on a device without unified memory, none on one with it.
        #[track_caller]
        fn holds(
            &self,
            case: &str,
            cb: &CommandBuffer,
            (before, copies): ([u64; 2], [u64; 2]),
            seen: impl Fn(u32) -> Seen,
        ) {
            let name = self.name;
            // A command buffer's counts go to the device's as it commits.
            ran(name, cb);
            let after = self.copies();
            let held = texels_of(&self.color, 0, 0, 4 * CELLS as usize);
            for (cell, texel) in held.as_chunks::<4>().0.iter().enumerate() {
                let shown = match texel {
                    [0, 0, 0, _] => Seen::Clear,
                    [red, green, ..] if red > green => Seen::First,
                    _ => Seen::Second,
                };
                let expected = seen(cell as u32);
                assert_eq!(shown, expected, "{name}: {case}: cell {cell}: {texel:?}");
            }
            let made = [after[0] - before[0], after[1] - before[1]];
            println!("{name}: {case}: {} copies of {} bytes", made[0], made[1]);
            let expected = match self.device.has_unified_memory() {
                true => [0, 0],
                false => copies,
            };
            assert_eq!(made, expected, "{name}: {case}: copies and their bytes");
        }
    }

    /// Draws `cell`, by a list or by a strip of one triangle.
    fn draw(
        encoder: &mut RenderCommandEncoder,
        cell: u32,
        (buffer, offset, index_type): (&Buffer, u64, IndexType),
    ) {
        let kind = match cell / 4 % 2 {
            0 => PrimitiveType::Triangle,
            _ => PrimitiveType::TriangleStrip,
        };
        let indices = IndexBuffer {
            buffer,
            offset,
            index_type,
        };
        (encoder.draw_indexed_primitives(kind, CORNERS, indices, 1, (cell * VERTICES) as i32, 0))
            .expect("a draw");
    }

    fn below(count: u32, seen: Seen) -> impl Fn(u32) -> Seen {
        move |cell| if cell < count { seen } else { Seen::Clear }
    }

    /// A range two draws or more of a command buffer read is copied once, one that a single draw
    /// reads never; and the next command buffer reads what the program wrote between the two.
    #[test]
    fn every_device_draws_from_one_copy_of_indices_draws_share() {
        each_device_in_both_forms(|name, _, device| {
            let scene = Scene::new(name, &device);
            for ty in [IndexType::UInt16, IndexType::UInt32] {
                let bytes = u64::from(CORNERS) * size_of(ty);
                let buffer = scene.indices(&FIRST, ty);
                let at = (&buffer, 16, ty);
                for (indices, seen) in [(FIRST, Seen::First), (SECOND, Seen::Second)] {
                    let mut contents = vec![0xff; 16];
                    contents.extend(bytes_of(&indices, ty));
                    write(&buffer, &contents);
                    for (count, copies) in [(1, 0), (2, 1), (CELLS, 1)] {
                        let (cb, before) = (scene.command_buffer(), scene.copies());
                        scene.draws(&cb, 0..count, at);
                        scene.holds(
                            &format!("{count} draws of {ty:?}, {seen:?}"),
                            &cb,
                            (before, [copies, copies * bytes]),
                            below(count, seen),
                        );
                    }
                }
            }
        });
    }

    /// Encoders in a row read one copy; two ranges of one buffer have one each.
    #[test]
    fn every_device_keeps_a_copy_of_indices_across_encoders() {
        each_device_in_both_forms(|name, _, device| {
            let scene = Scene::new(name, &device);
            let ty = IndexType::UInt16;
            let both = scene.indices(&[FIRST, SECOND].concat(), ty);
            let (cb, before) = (scene.command_buffer(), scene.copies());
            for from in [0, 8, 16, 24] {
                let mut encoder = scene.encoder(&cb, from == 0);
                for cell in from..from + 8 {
                    draw(
                        &mut encoder,
                        cell,
                        (&both, 16 + u64::from(cell % 2) * 6, ty),
                    );
                }
                encoder.end_encoding();
            }
            let seen = |cell| match (cell < 32, cell % 2) {
                (false, _) => Seen::Clear,
                (true, 0) => Seen::First,
                (true, _) => Seen::Second,
            };
            scene.holds("four encoders", &cb, (before, [2, 12]), seen);
        });
    }

    /// Indices of a buffer placed in a heap are copied as another buffer's are, and a blit into
    /// another buffer of the heap over the same bytes is a write of them.
    #[test]
    fn every_device_copies_indices_of_a_heap() {
        each_device_in_both_forms(|name, _, device| {
            let scene = Scene::new(name, &device);
            let ty = IndexType::UInt16;
            let len = 1 << 16;
            let block = (device.take_block(MemoryClass::Shared, len)).expect("a block");
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len,
            };
            let mut contents = vec![0xff; 16];
            contents.extend(bytes_of(&FIRST, ty));
            let second = scene.indices(&SECOND, ty);
            for written in [false, true] {
                let bytes = contents.len() as u64;
                let place = || (device.new_heap_buffer(heap, 256, bytes)).expect("a heap's buffer");
                let (buffer, over) = (place(), place());
                write(&buffer, &contents);
                let (cb, before) = (scene.command_buffer(), scene.copies());
                scene.draws(&cb, 0..8, (&buffer, 16, ty));
                if written {
                    scene.copy(&cb, &second, &over);
                }
                let mut encoder = scene.encoder(&cb, false);
                for cell in 8..16 {
                    draw(&mut encoder, cell, (&buffer, 16, ty));
                }
                encoder.end_encoding();
                let seen = |cell| match cell {
                    0..8 => Seen::First,
                    8..16 if written => Seen::Second,
                    8..16 => Seen::First,
                    _ => Seen::Clear,
                };
                let case = format!("a heap's, written through another {written}");
                scene.holds(&case, &cb, (before, [1, 6]), seen);
            }
        });
    }

    /// A blit that writes the indices between two draws of a command buffer: the draws after it
    /// read what it wrote, whether the ones before it had a copy or not.
    #[test]
    fn every_device_reads_indices_a_blit_wrote_after_the_copy() {
        each_device_in_both_forms(|name, _, device| {
            let scene = Scene::new(name, &device);
            let ty = IndexType::UInt16;
            let second = scene.indices(&SECOND, ty);
            for (ahead, copies) in [(0, 0), (1, 0), (8, 1)] {
                let buffer = scene.indices(&FIRST, ty);
                let (cb, before) = (scene.command_buffer(), scene.copies());
                // With no draw before it, the blit is the command buffer's first command.
                if ahead > 0 {
                    scene.draws(&cb, 0..ahead, (&buffer, 16, ty));
                }
                scene.copy(&cb, &second, &buffer);
                for from in [ahead, ahead + 8] {
                    let mut encoder = scene.encoder(&cb, from == 0);
                    for cell in from..from + 8 {
                        draw(&mut encoder, cell, (&buffer, 16, ty));
                    }
                    encoder.end_encoding();
                }
                let seen = |cell| match cell {
                    cell if cell < ahead => Seen::First,
                    cell if cell < ahead + 16 => Seen::Second,
                    _ => Seen::Clear,
                };
                let case = format!("a blit behind {ahead} draws");
                scene.holds(&case, &cb, (before, [copies, copies * 6]), seen);
            }
        });
    }

    /// A blit's copy that goes ahead of the segment too (`crate::joined`), into indices no draw
    /// before it read: the copy of them comes after it.
    #[test]
    fn every_device_copies_indices_behind_a_copy_that_went_ahead() {
        each_device_in_both_forms(|name, _, device| {
            let scene = Scene::new(name, &device);
            let ty = IndexType::UInt16;
            let (first, second) = (scene.indices(&FIRST, ty), scene.indices(&SECOND, ty));
            let written = scene.indices(&FIRST, ty);
            let ahead = || device.counters().metrics().copies_ahead;
            let (cb, before, blits) = (scene.command_buffer(), scene.copies(), ahead());
            scene.draws(&cb, 0..8, (&first, 16, ty));
            scene.copy(&cb, &second, &written);
            scene.draws(&cb, 8..16, (&written, 16, ty));
            let seen = |cell| match cell {
                0..8 => Seen::First,
                8..16 => Seen::Second,
                _ => Seen::Clear,
            };
            scene.holds("behind a copy ahead", &cb, (before, [2, 12]), seen);
            assert_eq!(ahead() - blits, 1, "{name}: the blit went ahead");
        });
    }

    /// A fragment function that adds 1 to the first index, after draws that share a copy of it: the
    /// next encoder's draws find the triangle with two corners the same, which covers nothing. So
    /// do those of the encoder of the write, behind a memory barrier.
    #[test]
    fn every_device_reads_indices_a_draw_wrote_after_the_copy() {
        let writes = library(&fixtures_dir().join("examples/lost_writes.ll"));
        let mut d = RenderPipelineDescriptor::new(stage(&writes, "lw_cover"));
        d.fragment = Some(stage(&writes, "lw_late_write"));
        let mut color = ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm);
        color.write_mask = ColorWriteMask::NONE;
        d.color_attachments[0] = Some(color);
        each_device_in_both_forms(|name, _, device| {
            let scene = Scene::new(name, &device);
            let writer = state(name, &device, &d);
            let format = PixelFormat::RGBA8Unorm;
            let mut stored = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
            stored.usage = TextureUsage::SHADER_WRITE;
            stored.storage_mode = StorageMode::Private;
            let index = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, index, 1)).expect("a grant");
            let stored =
                (device.new_texture(&stored, Some(index))).expect("a texture shaders write");
            let ty = IndexType::UInt32;
            for ahead in [1, 8] {
                let buffer = scene.indices(&FIRST, ty);
                let (cb, before) = (scene.command_buffer(), scene.copies());
                let mut encoder = scene.encoder(&cb, true);
                for cell in 0..ahead {
                    draw(&mut encoder, cell, (&buffer, 16, ty));
                }
                (encoder.set_render_pipeline_state(&writer)).expect("the state");
                let texel = |side| ScissorRect {
                    x: 0,
                    y: 0,
                    width: side,
                    height: side,
                };
                encoder.set_scissor_rect(texel(1));
                (encoder.set_fragment_texture(Some(&stored), 0)).expect("the texture");
                (encoder.set_fragment_buffer(Some(&buffer), 16, 0)).expect("the word");
                (encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)).expect("a draw");
                encoder.end_encoding();
                scene.draws(&cb, 32..64, (&buffer, 16, ty));
                let copies = u64::from(ahead > 1);
                let case = format!("a write behind {ahead} draws");
                let seen = below(ahead, Seen::First);
                scene.holds(&case, &cb, (before, [copies, copies * 12]), seen);
            }
        });
    }

    /// Past the ranges a segment tells apart, and past the bytes it copies, a draw reads its
    /// buffer.
    #[test]
    fn every_device_bounds_the_copies_of_indices() {
        each_device_in_both_forms(|name, _, device| {
            let scene = Scene::new(name, &device);
            let ty = IndexType::UInt16;
            const RANGES: u32 = 1100;
            let many: Vec<u32> = (0..RANGES).flat_map(|_| FIRST).collect();
            let many = scene.indices(&many, ty);
            let (cb, before) = (scene.command_buffer(), scene.copies());
            let mut encoder = scene.encoder(&cb, true);
            for range in 0..RANGES {
                for _ in 0..2 {
                    let at = 16 + u64::from(range) * 6;
                    draw(&mut encoder, range % CELLS, (&many, at, ty));
                }
            }
            encoder.end_encoding();
            let seen = below(CELLS, Seen::First);
            scene.holds("many ranges", &cb, (before, [1024, 1024 * 6]), seen);

            // Two ranges of 9 MiB, each a triangle, then one with no area over and over.
            const COUNT: u32 = 9 << 19;
            let bytes = u64::from(COUNT) * 2;
            let large = shared(&device, 2 * bytes);
            let mut contents = vec![0; 2 * bytes as usize];
            contents[..6].copy_from_slice(&bytes_of(&FIRST, ty));
            contents[bytes as usize..][..6].copy_from_slice(&bytes_of(&SECOND, ty));
            write(&large, &contents);
            let (cb, before) = (scene.command_buffer(), scene.copies());
            let mut encoder = scene.encoder(&cb, true);
            for cell in 0..4 {
                let indices = IndexBuffer {
                    buffer: &large,
                    offset: u64::from(cell % 2) * bytes,
                    index_type: ty,
                };
                let base = (cell * VERTICES) as i32;
                let kind = PrimitiveType::Triangle;
                (encoder.draw_indexed_primitives(kind, COUNT, indices, 1, base, 0))
                    .expect("a draw");
            }
            encoder.end_encoding();
            let seen = |cell| match cell {
                0 | 2 => Seen::First,
                1 | 3 => Seen::Second,
                _ => Seen::Clear,
            };
            scene.holds("many bytes", &cb, (before, [1, bytes]), seen);
        });
    }
}
