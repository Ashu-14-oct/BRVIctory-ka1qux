//! Texture layouts of the console GPU (RDNA2, GFX10.3): a texture's size and
//! alignment, where each mip and array slice starts, the address of each
//! element, and copies between tiled memory and linear rows.
//!
//! Units: an element is a texel, or a 4x4 block of a block-compressed
//! format. Mips of one array slice (or one depth slab of a thick 3D texture)
//! are stored together, smallest first: the mip tail (the small mips sharing
//! one block) at offset 0, mip 0 last.
//!
//! The algorithm follows AMD's address library (addrlib), as shipped in Mesa
//! under `src/amd/addrlib`: block dimensions, mip placement and mip tails
//! from `gfx10addrlib.cpp` and `addrlib2.cpp`
//! (`ComputeSurfaceInfoMacroTiled`, `ComputeThinBlockDimension`,
//! `GetMipTailDim`, `GetMaxNumMipsInTail`, `HwlComputeSurfaceInfoLinear`,
//! `ComputeSurfaceAddrFromCoordMacroTiled`), and the 256-byte micro tile
//! patterns in `MICRO` from `gfx10SwizzlePattern.h` (the RB+ tables, as on
//! RDNA2). addrlib carries this notice:
//!
//! Copyright (C) 2007-2026 Advanced Micro Devices, Inc. All rights reserved.
//! SPDX-License-Identifier: MIT
//!
//! Permission is hereby granted, free of charge, to any person obtaining a
//! copy of this software and associated documentation files (the
//! "Software"), to deal in the Software without restriction, including
//! without limitation the rights to use, copy, modify, merge, publish,
//! distribute, sublicense, and/or sell copies of the Software, and to permit
//! persons to whom the Software is furnished to do so, subject to the
//! following conditions: the above copyright notice and this permission
//! notice shall be included in all copies or substantial portions of the
//! Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
//! EXPRESS OR IMPLIED.

/// A swizzle mode, by its hardware number (addrlib's `ADDR_SW_*` order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Swizzle(pub u32);

impl Swizzle {
    pub const LINEAR: Swizzle = Swizzle(0);
    pub const SW_256B_S: Swizzle = Swizzle(1);
    pub const SW_256B_D: Swizzle = Swizzle(2);
    pub const SW_4KB_S: Swizzle = Swizzle(5);
    pub const SW_4KB_D: Swizzle = Swizzle(6);
    pub const SW_64KB_S: Swizzle = Swizzle(9);
    pub const SW_64KB_D: Swizzle = Swizzle(10);
    pub const SW_64KB_S_T: Swizzle = Swizzle(17);
    pub const SW_64KB_D_T: Swizzle = Swizzle(18);
    pub const SW_4KB_S_X: Swizzle = Swizzle(21);
    pub const SW_4KB_D_X: Swizzle = Swizzle(22);
    pub const SW_4KB_R_X: Swizzle = Swizzle(23);
    pub const SW_64KB_Z_X: Swizzle = Swizzle(24);
    pub const SW_64KB_S_X: Swizzle = Swizzle(25);
    pub const SW_64KB_D_X: Swizzle = Swizzle(26);
    pub const SW_64KB_R_X: Swizzle = Swizzle(27);

    /// log2 of the block size in bytes (0 for linear); `None` for modes
    /// GFX10 does not have.
    pub fn block_log2(self) -> Option<u32> {
        Some(match self.0 {
            0 => 0,
            1 | 2 => 8,
            5 | 6 | 21..=23 => 12,
            9 | 10 | 17 | 18 | 24..=27 => 16,
            _ => return None,
        })
    }

    fn standard(self) -> bool {
        matches!(self.0, 1 | 5 | 9 | 17 | 21 | 25)
    }

    fn display(self) -> bool {
        matches!(self.0, 2 | 6 | 10 | 18 | 22 | 26)
    }

    fn z_order(self) -> bool {
        self.0 == 24
    }

    /// Pipe and bank XOR modes (`_T`, `_X`): their addresses depend on the
    /// GPU's pipe configuration.
    pub fn xor(self) -> bool {
        self.0 >= 16
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dimension {
    Tex1d,
    Tex2d,
    Tex3d,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The description makes no texture (zero size, bad element size, a
    /// mode this dimension cannot use, too many mips).
    Invalid,
    /// A valid layout whose addressing is not implemented here.
    Unsupported,
    /// A buffer is smaller than the layout or the rows need.
    TooSmall,
}

/// One plane of a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Desc {
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth: u32,
    pub mips: u32,
    /// 1, 2, 4, 8 or 16.
    pub element_bytes: u32,
    /// Texels per element side: 1, or 4 for block compression.
    pub block: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

/// Elements along one side of mip `mip`, as data and copies see it: texels
/// halve rounding down (to at least 1), then round up to whole elements.
fn dim(texels: u32, mip: u32, block: u32) -> u32 {
    (texels >> mip).max(1).div_ceil(block)
}

/// Elements along one side of mip `mip` for placement (padding, tail,
/// offsets): addrlib halves mip 0's elements rounding up, which can be one
/// more than [`dim`] for odd sizes.
fn padded_dim(texels: u32, mip: u32, block: u32) -> u32 {
    texels.max(1).div_ceil(block).div_ceil(1 << mip)
}

/// Where one mip lives inside a slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mip {
    /// Size in elements (depth 1 unless the texture is 3D).
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// Padded size in elements: whole blocks, or the tail's share of one.
    pub pitch: u32,
    pub rows: u32,
    pub depth_pitch: u32,
    /// Byte offset of its first block in the slice (0 in the tail).
    pub offset: u64,
    /// In the mip tail: byte offset inside the tail block and the element
    /// position the mip starts at.
    pub tail: Option<Tail>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tail {
    pub offset: u32,
    pub x: u32,
    pub y: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    pub desc: Desc,
    /// Block dimensions in elements (linear: the pitch alignment, 1, 1).
    pub block: [u32; 3],
    /// 3D blocks span `block[2]` depth slices (GFX10 3D `S` and `D` modes).
    pub thick: bool,
    /// Array slices, depth slabs of `block[2]` slices (thick), or depth
    /// slices (thin and linear 3D).
    pub slices: u32,
    /// Bytes of one slice: its whole mip chain.
    pub slice_size: u64,
    pub size: u64,
    pub alignment: u64,
    /// The first mip in the tail; `mips.len()` without one.
    pub first_tail_mip: u32,
    pub mips: Vec<Mip>,
    /// Byte offsets inside a block of each element coordinate bit, per
    /// axis; empty for linear and unsupported modes.
    pattern: [Vec<u32>; 3],
}

/// Micro tile (256 bytes) patterns by log2 of the element size: for each
/// address bit, the element coordinate bit it takes (`x0`, `y1`, `z0`...),
/// `--` for the bits inside an element. Thin `S`, thin `D`, thick `S`
/// (also the `D` 3D modes). From addrlib's `GFX10_SW_256_S_RBPLUS`,
/// `GFX10_SW_256_D_RBPLUS` and `GFX10_SW_4K_S3_RBPLUS` patterns; the larger
/// blocks add bits Y, X (thin) or Y, X, Z (thick) in turn.
const MICRO: [[&[u8; 16]; 5]; 3] = [
    [
        b"x0x1x2x3y0y1y2y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1y2x2",
        b"------x0y0y1x1x2",
        b"--------y0y1x0x1",
    ],
    [
        b"x0x1x2y1y0y2x3y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1x2y2",
        b"------x0y0x1x2y1",
        b"--------x0y0x1y1",
    ],
    [
        b"x0x1z0y0z1y1x2z2",
        b"--x0z0y0z1y1x1z2",
        b"----x0y0z0y1x1z1",
        b"------x0z0y0x1z1",
        b"--------z0y0x0z1",
    ],
];

/// For each axis, the address bit each coordinate bit lands on.
fn pattern(kind: usize, element_log2: u32, block_log2: u32) -> [Vec<u32>; 3] {
    let mut axes: [Vec<u32>; 3] = Default::default();
    let micro = MICRO[kind][element_log2 as usize];
    for bit in 0..8u32 {
        let (axis, index) = (micro[2 * bit as usize], micro[2 * bit as usize + 1]);
        let axis = match axis {
            b'x' => 0,
            b'y' => 1,
            b'z' => 2,
            _ => continue,
        };
        let index = usize::from(index - b'0');
        let to = &mut axes[axis];
        if to.len() <= index {
            to.resize(index + 1, 0);
        }
        to[index] = bit;
    }
    let order: &[usize] = if kind == 2 { &[1, 0, 2] } else { &[1, 0] };
    for (bit, axis) in (8..block_log2).zip(order.iter().cycle()) {
        axes[*axis].push(bit);
    }
    axes
}

/// Byte offsets inside a block for coordinates 0..2^bits of one axis.
fn spread(bits: &[u32]) -> Vec<u32> {
    (0..1u32 << bits.len())
        .map(|c| {
            bits.iter()
                .enumerate()
                .map(|(i, &to)| ((c >> i) & 1) << to)
                .sum()
        })
        .collect()
}

const MAX_MIPS: u32 = 16;

/// The largest width, height and depth (or array size) accepted, in texels.
/// GFX10's image descriptors hold at most 16384 texels per side, so no
/// texture the GPU can use is refused. The bound also keeps every size
/// computed below within `u64` (and its `u32` steps), which unchecked
/// values from a title would otherwise overflow.
const MAX_EXTENT: u32 = 1 << 14;

/// 256-byte micro tile dimensions by log2 element size, 2D and 3D.
const BLOCK_256_2D: [[u32; 2]; 5] = [[16, 16], [16, 8], [8, 8], [8, 4], [4, 4]];
const BLOCK_256_3D: [[u32; 3]; 5] = [[8, 4, 8], [4, 4, 8], [4, 4, 4], [4, 2, 4], [2, 2, 4]];
const BLOCK_1K_3D: [[u32; 3]; 5] = [[16, 8, 8], [8, 8, 8], [8, 8, 4], [8, 4, 4], [4, 4, 4]];

impl Layout {
    pub fn new(desc: &Desc) -> Result<Layout, Error> {
        let d = *desc;
        let block_log2 = d.swizzle.block_log2().ok_or(Error::Invalid)?;
        let valid = (1..=MAX_EXTENT).contains(&d.width)
            && (1..=MAX_EXTENT).contains(&d.height)
            && (1..=MAX_EXTENT).contains(&d.depth)
            && (1..=MAX_MIPS).contains(&d.mips)
            && d.element_bytes.is_power_of_two()
            && d.element_bytes <= 16
            && matches!(d.block, 1 | 4)
            && d.samples.is_power_of_two()
            && d.samples <= 8
            && (d.samples == 1 || (d.dimension == Dimension::Tex2d && d.mips == 1))
            && (d.dimension != Dimension::Tex1d || d.height == 1)
            && (d.dimension != Dimension::Tex3d
                || matches!(d.swizzle.0, 0 | 5 | 9 | 17 | 21 | 24..=27));
        if !valid {
            return Err(Error::Invalid);
        }
        if block_log2 == 0 {
            Ok(Layout::linear(d))
        } else {
            Ok(Layout::tiled(d, block_log2))
        }
    }

    /// `HwlComputeSurfaceInfoLinear`: rows aligned to 256 bytes, mips packed
    /// smallest first, a 3D texture's depth slices each hold the chain.
    fn linear(d: Desc) -> Layout {
        let bpe = u64::from(d.element_bytes);
        let align = 256 / d.element_bytes;
        let three_d = d.dimension == Dimension::Tex3d;
        let mut mips = vec![];
        let mut offset = 0;
        for i in (0..d.mips).rev() {
            let h = padded_dim(d.height, i, d.block);
            let pitch = padded_dim(d.width, i, d.block).next_multiple_of(align);
            mips.push(Mip {
                width: dim(d.width, i, d.block),
                height: dim(d.height, i, d.block),
                depth: if three_d { dim(d.depth, i, 1) } else { 1 },
                pitch,
                rows: h,
                depth_pitch: if three_d { dim(d.depth, i, 1) } else { 1 },
                offset,
                tail: None,
            });
            offset += u64::from(pitch) * u64::from(h) * bpe;
        }
        mips.reverse();
        Layout {
            desc: d,
            block: [align, 1, 1],
            thick: false,
            slices: d.depth,
            slice_size: offset,
            size: offset * u64::from(d.depth),
            alignment: 256,
            first_tail_mip: d.mips,
            mips,
            pattern: Default::default(),
        }
    }

    fn tiled(d: Desc, block_log2: u32) -> Layout {
        let element_log2 = d.element_bytes.trailing_zeros();
        let bpe = u64::from(d.element_bytes);
        let block_bytes = 1u64 << block_log2;
        let thick = d.dimension == Dimension::Tex3d && (d.swizzle.standard() || d.swizzle.display());
        let block = if thick {
            // ComputeThickBlockDimension
            let amp = (block_log2 - 10) / 3;
            let rest = (block_log2 - 10) % 3;
            let b = BLOCK_1K_3D[element_log2 as usize];
            [b[0] << amp, b[1] << (amp + rest / 2), b[2] << (amp + u32::from(rest != 0))]
        } else {
            // ComputeThinBlockDimension
            let samples_log2 = d.samples.trailing_zeros();
            let elements_log2 = block_log2 - element_log2 - samples_log2;
            let wide = samples_log2 & 1 == 0 || block_log2 & 1 != 0;
            let w = (elements_log2 + u32::from(wide)) / 2;
            [1 << w, 1 << (elements_log2 - w), 1]
        };
        let slices = d.depth.next_multiple_of(block[2]);
        let three_d = d.dimension == Dimension::Tex3d;
        // Mip depths placed by a thick layout (thin ones store depth as
        // slices).
        let mip_depth = |i: u32| if thick { padded_dim(d.depth, i, 1) } else { 1 };
        let depth_of = |i: u32| if three_d { dim(d.depth, i, 1) } else { 1 };
        let (width, height) = (|i| dim(d.width, i, d.block), |i| dim(d.height, i, d.block));
        let padded = |i| (padded_dim(d.width, i, d.block), padded_dim(d.height, i, d.block));
        let mut mips = Vec::with_capacity(d.mips as usize);
        let mut first_tail_mip = d.mips;
        let mut slice_size = 0u64;
        if d.mips == 1 {
            mips.push(Mip {
                width: width(0),
                height: height(0),
                depth: depth_of(0),
                pitch: width(0).next_multiple_of(block[0]),
                rows: height(0).next_multiple_of(block[1]),
                depth_pitch: if three_d { slices } else { 1 },
                offset: 0,
                tail: None,
            });
            slice_size = u64::from(mips[0].pitch)
                * u64::from(mips[0].rows)
                * bpe
                * u64::from(d.samples);
        } else {
            // GetMipTailDim: the largest mip the tail takes.
            let mut tail_max = block;
            if thick {
                match block_log2 % 3 {
                    0 => tail_max[1] >>= 1,
                    1 => tail_max[0] >>= 1,
                    _ => tail_max[2] >>= 1,
                }
            } else {
                tail_max[0] >>= 1;
            }
            // GetMaxNumMipsInTail; 256-byte blocks have no tail
            // (`ComputeSurfaceInfoMicroTiled`).
            let effective = if thick {
                block_log2 - (block_log2 - 8) / 3
            } else {
                block_log2
            };
            let max_in_tail = match effective {
                8 => 0,
                9..=11 => 1 + (1 << (effective - 9)),
                _ => effective - 4,
            };
            // dsMipmapHtileFix: 8- and 16-bit depth enter the tail as 32-bit.
            let mut fixed = tail_max;
            if d.swizzle.z_order() && element_log2 <= 1 {
                let b = BLOCK_256_2D[element_log2 as usize];
                fixed[0] /= b[0] / BLOCK_256_2D[2][0];
                fixed[1] /= b[1] / BLOCK_256_2D[2][1];
            }
            let mut sizes = vec![];
            for i in 0..d.mips {
                let (w, h) = padded(i);
                if w <= fixed[0] && h <= fixed[1] && d.mips - i <= max_in_tail {
                    first_tail_mip = i;
                    slice_size += block_bytes / u64::from(block[2]);
                    break;
                }
                let pitch = w.next_multiple_of(block[0]);
                let rows = h.next_multiple_of(block[1]);
                let depth = mip_depth(i).next_multiple_of(block[2]);
                let one = u64::from(pitch) * u64::from(rows) * bpe;
                slice_size += one;
                sizes.push(one * u64::from(block[2]));
                mips.push(Mip {
                    width: width(i),
                    height: height(i),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if three_d { depth } else { 1 },
                    offset: 0,
                    tail: None,
                });
            }
            // Standard mips from the smallest up, after the tail block.
            let mut offset = if first_tail_mip < d.mips {
                block_bytes
            } else {
                0
            };
            for i in (0..first_tail_mip as usize).rev() {
                mips[i].offset = offset;
                offset += sizes[i];
            }
            let micro = if thick {
                let b = BLOCK_256_3D[element_log2 as usize];
                [b[0], b[1]]
            } else {
                BLOCK_256_2D[element_log2 as usize]
            };
            let (mut pitch, mut rows) = (tail_max[0], tail_max[1]);
            for i in first_tail_mip..d.mips {
                let m = max_in_tail - 1 - (i - first_tail_mip);
                let offset = if m > 6 { 16 << m } else { m << 8 };
                // Address bits 8.. of the offset, odd ones x, even ones y.
                let bits = |from: u32| (0..6).map(|b| ((offset >> (from + 2 * b)) & 1) << b).sum();
                let (mut x, mut y): (u32, u32) = (bits(9), bits(8));
                if block_log2 & 1 != 0 {
                    std::mem::swap(&mut x, &mut y);
                    if element_log2 & 1 != 0 {
                        y = (y << 1) | (x & 1);
                        x >>= 1;
                    }
                }
                mips.push(Mip {
                    width: width(i),
                    height: height(i),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if thick {
                        mip_depth(i).next_multiple_of(BLOCK_256_3D[element_log2 as usize][2])
                    } else {
                        1
                    },
                    offset: 0,
                    tail: Some(Tail {
                        offset,
                        x: x * micro[0],
                        y: y * micro[1],
                    }),
                });
                pitch = (pitch >> 1).max(micro[0]);
                rows = (rows >> 1).max(micro[1]);
            }
        }
        // Thick layouts store each depth slab's chain together.
        let slab = if thick { u64::from(block[2]) } else { 1 };
        let slice_size = slice_size * slab;
        let slices = slices / block[2];
        let addressable = !d.swizzle.xor() && d.samples == 1;
        let pattern = if addressable {
            let kind = if thick {
                2
            } else {
                usize::from(d.swizzle.display())
            };
            pattern(kind, element_log2, block_log2).map(|bits| spread(&bits))
        } else {
            Default::default()
        };
        Layout {
            desc: d,
            block,
            thick,
            slices,
            slice_size,
            size: slice_size * u64::from(slices),
            alignment: block_bytes,
            first_tail_mip,
            mips,
            pattern,
        }
    }

    /// Whether [`Layout::offset`] and the copies work for this layout:
    /// linear and the modes without pipe or bank XOR, single-sampled.
    ///
    /// shortcut: no addressing for the XOR modes (`_X`, `_T`) and MSAA;
    /// they need the GPU's pipe and bank configuration (Series X and S
    /// differ). Titles use them for render targets and depth, which the
    /// host renders; add them when a title copies into or out of one.
    pub fn addressable(&self) -> bool {
        self.desc.swizzle == Swizzle::LINEAR || !self.pattern[0].is_empty()
    }

    /// The slice and the depth inside it for `z` (an array slice or a 3D
    /// depth slice).
    fn split(&self, z: u32) -> (u32, u32) {
        if self.thick {
            (z / self.block[2], z % self.block[2])
        } else {
            (z, 0)
        }
    }

    /// Byte offset of element (`x`, `y`) of mip `mip` in array slice or
    /// depth slice `z`. Coordinates must lie inside the mip.
    pub fn offset(&self, mip: u32, x: u32, y: u32, z: u32) -> Result<u64, Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = if self.desc.dimension == Dimension::Tex3d {
            m.depth
        } else {
            self.slices
        };
        let inside = x < m.width && y < m.height && z < depth;
        if !inside || !self.addressable() {
            return Err(if inside {
                Error::Unsupported
            } else {
                Error::Invalid
            });
        }
        let (slice, z) = self.split(z);
        let base = u64::from(slice) * self.slice_size + m.offset;
        if self.desc.swizzle == Swizzle::LINEAR {
            let row = u64::from(y) * u64::from(m.pitch) + u64::from(x);
            return Ok(base + row * u64::from(self.desc.element_bytes));
        }
        Ok(base + self.row(m, y, z) + self.column(m, x))
    }

    /// The part of an address that depends on the row (and depth in a
    /// thick block).
    fn row(&self, m: &Mip, y: u32, z: u32) -> u64 {
        let [bw, bh, _] = self.block;
        let log2 = self.alignment.trailing_zeros();
        // In the tail the pattern of the shifted position gives the mip's
        // offset inside the tail block.
        let y = y + m.tail.map_or(0, |t| t.y);
        let blocks = u64::from(y / bh) * u64::from(m.pitch / bw);
        (blocks << log2) + u64::from(self.pattern[1][(y % bh) as usize] | self.pattern[2][z as usize])
    }

    /// The part of an address that depends on the column.
    fn column(&self, m: &Mip, x: u32) -> u64 {
        let bw = self.block[0];
        let x = x + m.tail.map_or(0, |t| t.x);
        (u64::from(x / bw) << self.alignment.trailing_zeros())
            + u64::from(self.pattern[0][(x % bw) as usize])
    }

    /// Depth slices a subresource of mip `mip` covers: the mip's depth for
    /// 3D textures, else 1 (one array slice).
    pub fn subresource_depth(&self, mip: u32) -> u32 {
        self.mips.get(mip as usize).map_or(0, |m| m.depth)
    }

    /// The bytes from the texture's start that mip `first` and the smaller
    /// ones take: the smaller a mip, the nearer the start it lies, so a
    /// title that streams textures has memory for the smaller mips only and
    /// another texture right behind them. All of the layout where slices
    /// follow each other (each holds its whole chain).
    pub fn bytes_from(&self, first: u32) -> u64 {
        let whole = first == 0
            || self.slices != 1
            || self.thick
            || self.desc.dimension == Dimension::Tex3d
            || self.desc.samples != 1
            || first >= self.desc.mips;
        if whole {
            return self.size;
        }
        self.mips[first as usize..]
            .iter()
            .map(|m| match m.tail {
                Some(_) => self.alignment,
                None => m.offset + u64::from(m.pitch) * u64::from(m.rows) * u64::from(self.desc.element_bytes),
            })
            .max()
            .unwrap_or(self.size)
            .min(self.size)
    }

    /// Copies one subresource out of tiled memory (the whole texture,
    /// [`Layout::size`] bytes, or the [`Layout::bytes_from`] of the mip)
    /// into linear rows: mip `mip` of array slice
    /// `slice` (3D: every depth slice of the mip, `slice` 0). Rows are
    /// `row_pitch` bytes apart, depth slices `depth_pitch`.
    pub fn detile(
        &self,
        tiled: &[u8],
        mip: u32,
        slice: u32,
        linear: &mut [u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk(
            Buffers::Detile { tiled, linear },
            mip,
            slice,
            row_pitch,
            depth_pitch,
        )
    }

    /// [`Layout::detile`] of a window of the texture's memory: `tiled`
    /// holds the bytes from byte `window` of the texture on, fewer than the
    /// whole texture. Only the elements of the subresource that lie in the
    /// window are written to `linear`; the rest of `linear` is left as it
    /// was. A window over all of the texture detiles the subresource whole.
    /// (After victory-fork's pull request #1130.)
    #[allow(clippy::too_many_arguments)]
    pub fn detile_window(
        &self,
        tiled: &[u8],
        window: u64,
        mip: u32,
        slice: u32,
        linear: &mut [u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        if window.checked_add(tiled.len() as u64).is_none_or(|end| end > self.size) {
            return Err(Error::TooSmall);
        }
        self.walk(
            Buffers::Window {
                tiled,
                window: window as usize,
                linear,
            },
            mip,
            slice,
            row_pitch,
            depth_pitch,
        )
    }

    /// The bytes of the texture's memory, `[start, end)` from its start,
    /// that subresource (`mip`, `slice`) lies in: what a change of memory
    /// outside them leaves the subresource as it was. `None` where depth
    /// slices or samples share blocks (3D, thick, multisampled layouts).
    pub fn subresource_span(&self, mip: u32, slice: u32) -> Option<(u64, u64)> {
        if self.thick || self.desc.dimension == Dimension::Tex3d || self.desc.samples != 1 || slice >= self.slices {
            return None;
        }
        let m = self.mips.get(mip as usize)?;
        let (s, _) = self.split(slice);
        let base = u64::from(s) * self.slice_size;
        let bytes = match m.tail {
            // The tail's mips share its first block.
            Some(_) => self.alignment,
            None => u64::from(m.pitch) * u64::from(m.rows) * u64::from(self.desc.element_bytes),
        };
        let end = (m.offset + bytes).min(self.slice_size);
        Some((base + m.offset, (base + end).min(self.size)))
    }

    /// The reverse of [`Layout::detile`]: linear rows into tiled memory.
    pub fn tile(
        &self,
        tiled: &mut [u8],
        mip: u32,
        slice: u32,
        linear: &[u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk(
            Buffers::Tile { tiled, linear },
            mip,
            slice,
            row_pitch,
            depth_pitch,
        )
    }

    /// Validates the whole subresource, then copies it between the layouts.
    fn walk(
        &self,
        mut copy: Buffers<'_>,
        mip: u32,
        slice: u32,
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = m.depth;
        let first = if self.desc.dimension == Dimension::Tex3d {
            if slice != 0 {
                return Err(Error::Invalid);
            }
            0
        } else {
            slice
        };
        if first >= self.slices {
            return Err(Error::Invalid);
        }
        if !self.addressable() {
            return Err(Error::Unsupported);
        }
        let n = self.desc.element_bytes as usize;
        let bytes = m.width as usize * n;
        let need = (depth as usize - 1)
            .checked_mul(depth_pitch)
            .zip((m.height as usize - 1).checked_mul(row_pitch))
            .and_then(|(depth_offset, row_offset)| depth_offset.checked_add(row_offset))
            .and_then(|offset| offset.checked_add(bytes))
            .ok_or(Error::TooSmall)?;
        // (A window of the memory is bounded by its caller, and each copy
        // takes what of it lies in the window.)
        let (tiled_len, linear_len) = match &copy {
            Buffers::Tile { tiled, linear } => (tiled.len(), linear.len()),
            Buffers::Detile { tiled, linear } => (tiled.len(), linear.len()),
            Buffers::Window { linear, .. } => (usize::MAX, linear.len()),
        };
        if tiled_len < self.bytes_from(mip) as usize || linear_len < need || row_pitch < bytes {
            return Err(Error::TooSmall);
        }
        if self.desc.swizzle == Swizzle::LINEAR {
            let tiled_pitch = m.pitch as usize * n;
            let height = m.height as usize;
            let tight = tiled_pitch == bytes && row_pitch == bytes;
            for z in 0..depth {
                let (s, _) = self.split(first + z);
                let base = (u64::from(s) * self.slice_size + m.offset) as usize;
                let linear_base = z as usize * depth_pitch;
                if tight {
                    // Batch adjacent rows. A single multi-megabyte copy can
                    // bypass the CPU cache and slow down reused textures.
                    const CHUNK: usize = 64 * 1024;
                    let slice_bytes = height * bytes;
                    for offset in (0..slice_bytes).step_by(CHUNK) {
                        copy.span(
                            base + offset,
                            linear_base + offset,
                            (slice_bytes - offset).min(CHUNK),
                        );
                    }
                } else {
                    for y in 0..height {
                        copy.span(base + y * tiled_pitch, linear_base + y * row_pitch, bytes);
                    }
                }
            }
            return Ok(());
        }

        // The low x bits that stay contiguous repeat in every block. Tail
        // origins are micro-tile aligned, so only a row's last run can be short.
        let run = self.pattern[0]
            .iter()
            .enumerate()
            .take_while(|&(x, &offset)| offset as usize == x * n)
            .count();
        match run * n {
            4 => self.walk_runs::<4>(m, first, row_pitch, depth_pitch, &mut copy),
            8 => self.walk_runs::<8>(m, first, row_pitch, depth_pitch, &mut copy),
            16 => self.walk_runs::<16>(m, first, row_pitch, depth_pitch, &mut copy),
            32 => self.walk_runs::<32>(m, first, row_pitch, depth_pitch, &mut copy),
            _ => unreachable!("GFX10 contiguous run width"),
        }
        Ok(())
    }

    fn walk_runs<const N: usize>(
        &self,
        m: &Mip,
        first: u32,
        row_pitch: usize,
        depth_pitch: usize,
        copy: &mut Buffers<'_>,
    ) {
        let n = self.desc.element_bytes as usize;
        let run = N / n;
        let bytes = m.width as usize * n;
        // Column indices in N-byte units, the same for every row and slice.
        let columns: Vec<_> = (0..bytes / N)
            .map(|i| self.column(m, (i * run) as u32) as usize / N)
            .collect();
        let end = columns.len() * N;
        let last = (end < bytes).then(|| self.column(m, (end / n) as u32) as usize);
        // Short runs go two rows at a time, so writes to nearby tiled
        // addresses stay together; 32-byte runs are wide enough alone.
        let rows = if N < 32 { 2 } else { 1 };
        let bd = self.block[2];
        for slab in (0..m.depth).step_by(bd as usize) {
            let (slice, _) = self.split(first + slab);
            let base = u64::from(slice) * self.slice_size + m.offset;
            for y in (0..m.height).step_by(rows) {
                // Tail origins and row pairs both start on an even y; the low
                // y bit gives the distance to the second row in the block.
                let second = (rows == 2 && y + 1 < m.height).then(|| self.pattern[1][1] as usize);
                let row = base + self.row(m, y, 0);
                // The depth slices of a slab share the same blocks.
                for inner in 0..bd.min(m.depth - slab) {
                    let t = row as usize + self.pattern[2][inner as usize] as usize;
                    let l = (slab + inner) as usize * depth_pitch + y as usize * row_pitch;
                    copy.runs::<N>(&columns, t, l, row_pitch, second);
                    if let Some(col) = last {
                        copy.span(t + col, l + end, bytes - end);
                        if let Some(dy) = second {
                            copy.span(t + dy + col, l + row_pitch + end, bytes - end);
                        }
                    }
                }
            }
        }
    }
}

/// The two directions of a copy: tiled memory into linear rows, or back.
enum Buffers<'a> {
    Detile {
        tiled: &'a [u8],
        linear: &'a mut [u8],
    },
    Tile {
        tiled: &'a mut [u8],
        linear: &'a [u8],
    },
    /// Detiling from the bytes `tiled` of the texture's memory that start
    /// at byte `window` of it: what lies outside them is not copied.
    Window {
        tiled: &'a [u8],
        window: usize,
        linear: &'a mut [u8],
    },
}

impl Buffers<'_> {
    /// One run of `len` bytes, at `t` in tiled memory and `l` in the rows.
    fn span(&mut self, t: usize, l: usize, len: usize) {
        match self {
            Self::Detile { tiled, linear } => {
                linear[l..][..len].copy_from_slice(&tiled[t..][..len])
            }
            Self::Tile { tiled, linear } => tiled[t..][..len].copy_from_slice(&linear[l..][..len]),
            Self::Window { tiled, window, linear } => {
                let from = t.max(*window);
                let to = (t + len).min(*window + tiled.len());
                if from < to {
                    linear[l + (from - t)..][..to - from].copy_from_slice(&tiled[from - *window..to - *window]);
                }
            }
        }
    }

    /// A row of N-byte runs (contiguous in the rows, `columns` N-byte units
    /// from `t` in tiled memory), and the row `pitch` below it when `second`
    /// gives that row's distance in tiled memory.
    fn runs<const N: usize>(
        &mut self,
        columns: &[usize],
        t: usize,
        l: usize,
        pitch: usize,
        second: Option<usize>,
    ) {
        let len = columns.len() * N;
        match self {
            Self::Window { tiled, window, .. } => {
                let start = *window;
                let end = start + tiled.len();
                // Column offsets increase with x. Keep the columns that
                // could overlap either row; span clips any partial runs.
                let lower_row = t + second.unwrap_or(0);
                let first = columns.partition_point(|&x| lower_row + x * N + N <= start);
                let remaining = &columns[first..];
                let count = remaining.partition_point(|&x| t + x * N < end);
                for (i, &x) in remaining[..count].iter().enumerate() {
                    let offset = (first + i) * N;
                    self.span(t + x * N, l + offset, N);
                    if let Some(dy) = second {
                        self.span(t + dy + x * N, l + pitch + offset, N);
                    }
                }
            }
            Self::Detile { tiled, linear } => {
                let (src, _) = tiled[t..].as_chunks::<N>();
                let (top, rest) = linear[l..].split_at_mut(len);
                let (top, _) = top.as_chunks_mut::<N>();
                if let Some(dy) = second {
                    let (bottom, _) = rest[pitch - len..][..len].as_chunks_mut::<N>();
                    for ((a, b), &x) in top.iter_mut().zip(bottom).zip(columns) {
                        *a = src[x];
                        *b = src[x + dy / N];
                    }
                } else {
                    for (out, &x) in top.iter_mut().zip(columns) {
                        *out = src[x];
                    }
                }
            }
            Self::Tile { tiled, linear } => {
                let (dst, _) = tiled[t..].as_chunks_mut::<N>();
                let (top, rest) = linear[l..].split_at(len);
                let (top, _) = top.as_chunks::<N>();
                if let Some(dy) = second {
                    let (bottom, _) = rest[pitch - len..][..len].as_chunks::<N>();
                    for ((a, b), &x) in top.iter().zip(bottom).zip(columns) {
                        dst[x] = *a;
                        dst[x + dy / N] = *b;
                    }
                } else {
                    for (value, &x) in top.iter().zip(columns) {
                        dst[x] = *value;
                    }
                }
            }
        }
    }
}

/// What a DXGI format stores per element: bytes, texels per element side
/// (4 for block compression), and whether its stencil is a second plane
/// (the GPU keeps depth and stencil apart).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Format {
    pub bytes: u32,
    pub block: u32,
    pub stencil: bool,
}

/// By DXGI format number. `None` for 96-bit, 1-bit, packed 4:2:2 and video
/// formats.
///
/// shortcut: those formats have no layout here; add them when a title uses
/// one.
pub fn format(dxgi: u32) -> Option<Format> {
    let (bytes, block, stencil) = match dxgi {
        1..=4 => (16, 1, false),
        9..=18 => (8, 1, false),
        19..=22 | 44..=47 => (4, 1, true),
        23..=43 | 67 | 87..=93 | 116 | 117 => (4, 1, false),
        48..=59 | 85 | 86 | 115 => (2, 1, false),
        118..=120 => (2, 1, true),
        60..=65 => (1, 1, false),
        70..=72 | 79..=81 => (8, 4, false),
        73..=78 | 82..=84 | 94..=99 => (16, 4, false),
        _ => return None,
    };
    Some(Format {
        bytes,
        block,
        stencil,
    })
}

/// A texture as the console allocates it: a D3D12-style description with
/// a swizzle mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDesc {
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth_or_array: u32,
    /// 0: the full chain.
    pub mips: u32,
    /// DXGI format number.
    pub format: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plane {
    /// From the start of the texture.
    pub offset: u64,
    pub stencil: bool,
    pub layout: Layout,
}

/// Every data plane of a texture (depth, then stencil), placed one after
/// the other.
///
/// shortcut: no compression metadata planes (HTILE, CMASK, FMASK, DCC);
/// the console adds them to render targets and depth buffers unless the
/// description denies them, so those are smaller here than on the console.
/// The host GPU renders them, so nothing reads that memory; add the planes
/// if a title sizes a pool from console sizes and runs out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Texture {
    pub planes: Vec<Plane>,
    pub size: u64,
    pub alignment: u64,
}

impl Texture {
    pub fn new(desc: &TextureDesc) -> Result<Texture, Error> {
        let f = format(desc.format).ok_or(Error::Invalid)?;
        let depth3d = if desc.dimension == Dimension::Tex3d {
            desc.depth_or_array
        } else {
            1
        };
        let mips = match desc.mips {
            0 => 32 - desc.width.max(desc.height).max(depth3d).max(1).leading_zeros(),
            n => n,
        };
        let plane = |bytes| Desc {
            dimension: desc.dimension,
            width: desc.width,
            height: desc.height,
            depth: desc.depth_or_array,
            mips,
            element_bytes: bytes,
            block: f.block,
            samples: desc.samples.max(1),
            swizzle: desc.swizzle,
        };
        let mut planes = vec![Plane {
            offset: 0,
            stencil: false,
            layout: Layout::new(&plane(f.bytes))?,
        }];
        if f.stencil {
            let layout = Layout::new(&plane(1))?;
            let offset = planes[0].layout.size.next_multiple_of(layout.alignment);
            planes.push(Plane {
                offset,
                stencil: true,
                layout,
            });
        }
        let last = &planes[planes.len() - 1];
        let size = last.offset + last.layout.size;
        let alignment = planes.iter().map(|p| p.layout.alignment).max().unwrap_or(1);
        Ok(Texture {
            planes,
            size,
            alignment,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(w: u32, h: u32, mips: u32, bpe: u32, swizzle: Swizzle) -> Desc {
        Desc {
            dimension: Dimension::Tex2d,
            width: w,
            height: h,
            depth: 1,
            mips,
            element_bytes: bpe,
            block: 1,
            samples: 1,
            swizzle,
        }
    }

    /// Sizes past the hardware's 16384 texels per side are refused instead
    /// of overflowing the size arithmetic (found by random-input testing).
    #[test]
    fn extents_past_the_hardware_limit_are_invalid() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_64KB_D_X] {
            let largest = Layout::new(&desc(MAX_EXTENT, MAX_EXTENT, 15, 16, swizzle)).unwrap();
            assert!(largest.size >= u64::from(MAX_EXTENT) * u64::from(MAX_EXTENT) * 16);
            for (w, h) in [
                (MAX_EXTENT + 1, 1),
                (1, MAX_EXTENT + 1),
                (u32::MAX, u32::MAX),
            ] {
                let result = Layout::new(&desc(w, h, 1, 16, swizzle));
                assert_eq!(result, Err(Error::Invalid), "{w}x{h}");
            }
            let mut deep = desc(1, 1, 1, 16, swizzle);
            deep.depth = u32::MAX;
            assert_eq!(Layout::new(&deep), Err(Error::Invalid));
        }
    }

    #[test]
    fn linear_volume_depth_pitch_follows_the_mip() {
        let d = Desc {
            dimension: Dimension::Tex3d,
            depth: 16,
            ..desc(16, 16, 5, 4, Swizzle::LINEAR)
        };
        let l = Layout::new(&d).unwrap();
        assert_eq!(
            l.mips.iter().map(|m| m.depth_pitch).collect::<Vec<_>>(),
            [16, 8, 4, 2, 1]
        );
    }

    #[test]
    fn tightly_packed_linear_volume_keeps_depth_padding() {
        let height = 257;
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 3,
            ..desc(64, height, 2, 4, Swizzle::LINEAR)
        })
        .unwrap();
        let row_pitch = 64 * 4;
        let active_bytes = row_pitch * height as usize;
        let depth_pitch = active_bytes + 13;
        let mut linear = vec![0xcc; depth_pitch * 3];
        for (z, slice) in linear.chunks_exact_mut(depth_pitch).enumerate() {
            slice[..active_bytes].fill(z as u8 + 1);
        }

        let mut tiled = vec![0; layout.size as usize];
        layout.tile(&mut tiled, 0, 0, &linear, row_pitch, depth_pitch).unwrap();
        for (z, slice) in linear.chunks_exact(depth_pitch).enumerate() {
            let offset = layout.offset(0, 0, 0, z as u32).unwrap() as usize;
            assert_eq!(&tiled[offset..offset + active_bytes], &slice[..active_bytes]);
        }

        let mut back = vec![0xcc; linear.len()];
        layout.detile(&tiled, 0, 0, &mut back, row_pitch, depth_pitch).unwrap();
        assert_eq!(back, linear);
    }

    #[test]
    fn blocks_hold_their_size_in_elements() {
        for log2 in [8u32, 12, 16] {
            let swizzle = match log2 {
                8 => Swizzle::SW_256B_S,
                12 => Swizzle::SW_4KB_S,
                _ => Swizzle::SW_64KB_D,
            };
            for e in 0..5 {
                let l = Layout::new(&desc(1, 1, 1, 1 << e, swizzle)).unwrap();
                let [w, h, d] = l.block;
                assert_eq!(u64::from(w * h * d) << e, 1 << log2, "{log2} {e}");
                // The pattern covers exactly the block's coordinates.
                assert_eq!(l.pattern[0].len() as u32, w);
                assert_eq!(l.pattern[1].len() as u32, h);
            }
        }
        // 64 KiB, 16-byte elements: 64x64 (a 256x256 BC7 texture).
        let l = Layout::new(&desc(64, 64, 1, 16, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.block, [64, 64, 1]);
        assert_eq!((l.size, l.alignment), (65536, 65536));
    }

    /// Every element of every mip and slice lands on its own address, inside
    /// the texture, and tiling then detiling gives the rows back.
    /// Active bytes copied per second on synthetic surfaces:
    /// `cargo test --release -p victory-formats detile_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn detile_throughput() {
        use std::hint::black_box;
        use std::time::Instant;

        let bc = |n, swizzle| Desc {
            block: 4,
            ..desc(4096, 4096, 13, n, swizzle)
        };
        let cases = [
            ("BC7 64KB_D", bc(16, Swizzle::SW_64KB_D), 0),
            ("BC7 64KB_S", bc(16, Swizzle::SW_64KB_S), 0),
            ("BC1 64KB_D", bc(8, Swizzle::SW_64KB_D), 0),
            (
                "RGBA8 64KB_D",
                desc(1920, 1080, 1, 4, Swizzle::SW_64KB_D),
                0,
            ),
            ("RGBA8 4KB_S", desc(1920, 1080, 1, 4, Swizzle::SW_4KB_S), 0),
            ("RGBA8 linear tight", desc(1920, 1080, 1, 4, Swizzle::LINEAR), 0),
            ("RGBA8 linear tall", desc(64, 2048, 1, 4, Swizzle::LINEAR), 0),
            ("RGBA8 linear padded", desc(1919, 1080, 1, 4, Swizzle::LINEAR), 0),
            ("BC7 64KB_D tail", bc(16, Swizzle::SW_64KB_D), 5),
            (
                "RGBA8 3D 4KB_S",
                Desc {
                    dimension: Dimension::Tex3d,
                    depth: 64,
                    ..desc(128, 128, 1, 4, Swizzle::SW_4KB_S)
                },
                0,
            ),
        ];
        for (name, d, mip) in cases {
            let layout = Layout::new(&d).unwrap();
            let m = layout.mips[mip as usize];
            let row = m.width as usize * d.element_bytes as usize;
            let plane = row * m.height as usize;
            let bytes = plane * m.depth as usize;
            let mut tiled = vec![0x5a; layout.size as usize];
            let mut linear = vec![0; bytes];
            let runs = (256usize << 20).div_ceil(bytes);
            for detile in [true, false] {
                let mut copy = || {
                    if detile {
                        layout.detile(
                            black_box(&tiled),
                            mip,
                            0,
                            black_box(&mut linear),
                            row,
                            plane,
                        )
                    } else {
                        layout.tile(
                            black_box(&mut tiled),
                            mip,
                            0,
                            black_box(&linear),
                            row,
                            plane,
                        )
                    }
                    .unwrap();
                };
                copy();
                let start = Instant::now();
                for _ in 0..runs {
                    copy();
                }
                let rate = (bytes * runs) as f64 / start.elapsed().as_secs_f64() / 1e6;
                let op = if detile { "detile" } else { "tile" };
                println!("{name} {op}: {rate:.1} MB/s");
            }
        }
    }

    #[test]
    fn addresses_are_a_bijection_and_copies_round_trip() {
        let cases = [
            desc(64, 64, 7, 16, Swizzle::SW_64KB_D),
            desc(100, 60, 7, 4, Swizzle::SW_64KB_D),
            desc(250, 175, 8, 8, Swizzle::SW_4KB_S),
            desc(33, 17, 6, 1, Swizzle::SW_4KB_D),
            desc(40, 9, 3, 2, Swizzle::SW_64KB_S),
            desc(30, 20, 5, 4, Swizzle::LINEAR),
            desc(83, 31, 6, 1, Swizzle::SW_256B_S),
            Desc {
                block: 4,
                ..desc(109, 71, 6, 16, Swizzle::SW_256B_D)
            },
            Desc {
                depth: 3,
                ..desc(70, 70, 4, 16, Swizzle::SW_4KB_S)
            },
            Desc {
                dimension: Dimension::Tex3d,
                depth: 16,
                ..desc(64, 32, 7, 4, Swizzle::SW_4KB_S)
            },
        ];
        // Odd dimensions exercise a short final run and an unpaired row.
        // Cross a block boundary for every addressable pattern and run width.
        let arrays = [
            Swizzle::LINEAR,
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
        ]
        .into_iter()
        .flat_map(|swizzle| {
            [1, 2, 4, 8, 16].map(|n| Desc {
                depth: 2,
                ..desc(259, 19, 8, n, swizzle)
            })
        });
        let volumes = [Swizzle::LINEAR, Swizzle::SW_4KB_S, Swizzle::SW_64KB_S]
            .into_iter()
            .flat_map(|swizzle| {
                [1, 2, 4, 8, 16].map(|n| Desc {
                    dimension: Dimension::Tex3d,
                    depth: 35,
                    ..desc(37, 19, 6, n, swizzle)
                })
            });
        for d in cases.into_iter().chain(arrays).chain(volumes) {
            let l = Layout::new(&d).unwrap();
            let mut seen = vec![false; l.size as usize];
            let mut tiled = vec![0xcc; l.size as usize];
            let mut expected = tiled.clone();
            let n = d.element_bytes as usize;
            let slices = if d.dimension == Dimension::Tex3d { 1 } else { d.depth };
            for slice in 0..slices {
                for mip in 0..d.mips {
                    let m = l.mips[mip as usize];
                    let active = m.width as usize * n;
                    let row = active + 13;
                    let plane = row * m.height as usize + 11;
                    let linear: Vec<u8> = (0..plane * m.depth as usize)
                        .map(|i| {
                            ((i ^ (i >> 8) ^ (i >> 16)) + mip as usize * 13 + slice as usize) as u8
                        })
                        .collect();
                    l.tile(&mut tiled, mip, slice, &linear, row, plane).unwrap();
                    let mut back = vec![0xcc; linear.len()];
                    l.detile(&tiled, mip, slice, &mut back, row, plane).unwrap();
                    for z in 0..m.depth {
                        let base = z as usize * plane;
                        for y in 0..m.height {
                            let start = base + y as usize * row;
                            assert_eq!(back[start..start + active], linear[start..start + active]);
                            assert!(back[start + active..start + row].iter().all(|&b| b == 0xcc));
                            for x in 0..m.width {
                                let at = l.offset(mip, x, y, slice + z).unwrap() as usize;
                                let source = start + x as usize * n;
                                expected[at..at + n].copy_from_slice(&linear[source..source + n]);
                                assert!(at + n <= seen.len(), "{d:?} mip {mip} outside");
                                assert!(at.is_multiple_of(n));
                                assert!(!seen[at], "{d:?} mip {mip} ({x},{y},{z}) twice");
                                seen[at] = true;
                            }
                        }
                        assert!(back[base + plane - 11..base + plane].iter().all(|&b| b == 0xcc));
                    }
                    assert!(tiled == expected, "{d:?} mip {mip} slice {slice}");
                }
            }
        }
    }

    #[test]
    fn copy_errors_precede_writes_in_both_directions() {
        for (swizzle, samples, mip, slice, error) in [
            (Swizzle::SW_64KB_D_X, 1, 0, 0, Error::Unsupported),
            (Swizzle::SW_64KB_S_X, 1, 0, 0, Error::Unsupported),
            (Swizzle::SW_64KB_S_T, 1, 0, 0, Error::Unsupported),
            (Swizzle::SW_64KB_D, 2, 0, 0, Error::Unsupported),
            (Swizzle::SW_64KB_D_X, 1, 1, 0, Error::Invalid),
            (Swizzle::SW_64KB_S_X, 1, 0, 1, Error::Invalid),
            (Swizzle::SW_64KB_D, 1, 0, 0, Error::TooSmall),
        ] {
            let l = Layout::new(&Desc {
                samples,
                ..desc(17, 9, 1, 16, swizzle)
            })
            .unwrap();
            let mut tiled = [0xac];
            let mut linear = [0xdc];
            assert_eq!(l.tile(&mut tiled, mip, slice, &linear, 0, 0), Err(error));
            assert_eq!(l.detile(&tiled, mip, slice, &mut linear, 0, 0), Err(error));
            assert_eq!((tiled, linear), ([0xac], [0xdc]));
        }
        let l = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 2,
            ..desc(4, 2, 1, 4, Swizzle::SW_4KB_S)
        })
        .unwrap();
        assert_eq!(l.tile(&mut [], 0, 1, &[], 0, 0), Err(Error::Invalid));
        assert_eq!(l.detile(&[], 0, 1, &mut [], 0, 0), Err(Error::Invalid));
    }

    #[test]
    fn tiled_chunks_match_element_offsets_with_odd_row_pitches() {
        for swizzle in [
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
        ] {
            for n in [1, 2, 4, 8, 16] {
                let l = Layout::new(&Desc {
                    depth: 2,
                    ..desc(73, 39, 7, n, swizzle)
                })
                .unwrap();
                let n = n as usize;
                let tiled: Vec<_> = (0..l.size)
                    .map(|i| (i.wrapping_mul(0x9e37_79b9) >> 24) as u8)
                    .collect();
                let mut retiled = vec![0xbb; tiled.len()];
                let mut expected_tiled = retiled.clone();
                for slice in 0..l.slices {
                    for (mip, m) in l.mips.iter().enumerate() {
                        let mip = mip as u32;
                        let bytes = m.width as usize * n;
                        let pitch = bytes + 3;
                        // Keep padding between rows, with exactly the active
                        // bytes in the last row.
                        let len = (m.height as usize - 1) * pitch + bytes;
                        let mut linear = vec![0xcc; len];
                        let mut expected = linear.clone();
                        for y in 0..m.height {
                            for x in 0..m.width {
                                let src = l.offset(mip, x, y, slice).unwrap() as usize;
                                let dst = y as usize * pitch + x as usize * n;
                                expected[dst..][..n].copy_from_slice(&tiled[src..][..n]);
                                expected_tiled[src..][..n].copy_from_slice(&tiled[src..][..n]);
                            }
                        }
                        l.detile(&tiled, mip, slice, &mut linear, pitch, len)
                            .unwrap();
                        assert_eq!(linear, expected, "{swizzle:?} {n} mip {mip} slice {slice}");
                        l.tile(&mut retiled, mip, slice, &expected, pitch, len)
                            .unwrap();
                    }
                }
                assert_eq!(retiled, expected_tiled, "{swizzle:?} {n}");
            }
        }
    }

    /// A window of the memory detiles the elements that lie in it and
    /// nothing else: windows that cover a subresource's span
    /// ([`Layout::subresource_span`]) piece by piece detile it as whole, a
    /// window outside the span writes nothing, and the whole memory as one
    /// window is `detile`.
    #[test]
    fn windows_detile_what_lies_in_them_and_spans_hold_their_subresource() {
        let cases = [
            desc(64, 64, 7, 16, Swizzle::SW_64KB_D),
            desc(100, 60, 7, 4, Swizzle::SW_64KB_D),
            desc(250, 175, 8, 8, Swizzle::SW_4KB_S),
            desc(33, 17, 6, 1, Swizzle::SW_4KB_D),
            desc(40, 9, 3, 2, Swizzle::SW_64KB_S),
            desc(30, 20, 5, 4, Swizzle::LINEAR),
            desc(83, 31, 6, 1, Swizzle::SW_256B_S),
            desc(300, 200, 9, 4, Swizzle::SW_64KB_D_X),
            Desc {
                block: 4,
                ..desc(109, 71, 6, 16, Swizzle::SW_256B_D)
            },
            Desc {
                depth: 3,
                ..desc(70, 70, 4, 16, Swizzle::SW_4KB_S)
            },
            Desc {
                depth: 4,
                ..desc(517, 260, 10, 4, Swizzle::SW_64KB_S)
            },
        ];
        for d in cases {
            let Ok(l) = Layout::new(&d) else {
                continue;
            };
            if !l.addressable() {
                continue;
            }
            let n = d.element_bytes as usize;
            let tiled: Vec<u8> = (0..l.size).map(|i| (i.wrapping_mul(0x9e37_79b9) >> 24) as u8 | 1).collect();
            for slice in 0..l.slices {
                for (mip, m) in l.mips.iter().enumerate() {
                    let mip = mip as u32;
                    let pitch = m.width as usize * n + 5;
                    let len = (m.height as usize - 1) * pitch + m.width as usize * n;
                    let mut whole = vec![0u8; len];
                    l.detile(&tiled, mip, slice, &mut whole, pitch, len).unwrap();
                    let mut one = vec![0u8; len];
                    l.detile_window(&tiled, 0, mip, slice, &mut one, pitch, len).unwrap();
                    assert_eq!(one, whole, "{d:?} mip {mip} slice {slice}: one window");
                    let (start, end) = l.subresource_span(mip, slice).unwrap();
                    assert!(start < end && end <= l.size);
                    // Pieces of an odd size that do not line up with blocks.
                    for piece in [997u64, 4096, 65536] {
                        let mut pieces = vec![0u8; len];
                        let mut at = start;
                        while at < end {
                            let to = (at + piece).min(end);
                            l.detile_window(
                                &tiled[at as usize..to as usize],
                                at,
                                mip,
                                slice,
                                &mut pieces,
                                pitch,
                                len,
                            )
                            .unwrap();
                            at = to;
                        }
                        assert_eq!(pieces, whole, "{d:?} mip {mip} slice {slice}: pieces of {piece}");
                    }
                    // The memory before and after the span: nothing written.
                    let mut untouched = vec![0u8; len];
                    l.detile_window(&tiled[..start as usize], 0, mip, slice, &mut untouched, pitch, len)
                        .unwrap();
                    l.detile_window(&tiled[end as usize..], end, mip, slice, &mut untouched, pitch, len)
                        .unwrap();
                    assert!(untouched.iter().all(|&b| b == 0), "{d:?} mip {mip} slice {slice}: outside");
                }
            }
            // A window past the memory is refused.
            let mut linear = vec![0u8; 1 << 20];
            assert!(l.detile_window(&tiled[..2], l.size - 1, 0, 0, &mut linear, 1 << 12, 1 << 20).is_err());
        }
    }

    /// Hand-checked: in a 64 KiB `D` block of 4-byte elements, x bits go to
    /// address bits 2, 3, 6, 9, 11, 13, 15 and y bits to 4, 5, 7, 8, 10, 12,
    /// 14; a 4 KiB `S` block of 16-byte elements is 16x16 with y first.
    #[test]
    fn hand_checked_addresses() {
        let l = Layout::new(&desc(128, 128, 1, 4, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.offset(0, 1, 0, 0), Ok(1 << 2));
        assert_eq!(l.offset(0, 4, 0, 0), Ok(1 << 6));
        assert_eq!(l.offset(0, 0, 4, 0), Ok(1 << 7));
        assert_eq!(l.offset(0, 0, 8, 0), Ok(1 << 8));
        assert_eq!(l.offset(0, 64, 64, 0), Ok((1 << 15) | (1 << 14)));
        let l = Layout::new(&desc(32, 32, 1, 16, Swizzle::SW_4KB_S)).unwrap();
        assert_eq!(l.block, [16, 16, 1]);
        assert_eq!(l.offset(0, 0, 1, 0), Ok(1 << 4));
        assert_eq!(l.offset(0, 1, 0, 0), Ok(1 << 6));
        // Blocks row by row: (16, 0) is the second block, (0, 16) the third.
        assert_eq!(l.offset(0, 16, 0, 0), Ok(4096));
        assert_eq!(l.offset(0, 0, 16, 0), Ok(8192));
    }

    /// A 256x256 BC7 chain in 64 KiB `D`: one tail block holding mips 1-8,
    /// then mip 0; mip 1 sits at x = 32 elements, 32 KiB into the tail.
    #[test]
    fn mip_tail_comes_first() {
        let l = Layout::new(&desc(64, 64, 9, 16, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.first_tail_mip, 1);
        assert_eq!(l.size, 2 * 65536);
        assert_eq!(l.mips[0].offset, 65536);
        assert_eq!(
            l.mips[1].tail,
            Some(Tail {
                offset: 32768,
                x: 32,
                y: 0
            })
        );
        assert_eq!(l.offset(1, 0, 0, 0), Ok(32768));
        // 4 KiB blocks hold fewer tail mips: 16x16 BC7 mips stay outside.
        let l = Layout::new(&desc(64, 64, 9, 16, Swizzle::SW_4KB_S)).unwrap();
        assert_eq!(l.first_tail_mip, 3);
        assert_eq!(l.mips[2].offset, 4096);
        assert_eq!(l.mips[1].offset, 8192);
        assert_eq!(l.mips[0].offset, 8192 + 16384);
    }

    /// The smaller mips lie first: they are read from the memory that holds
    /// them alone, as from the whole texture's.
    #[test]
    fn smaller_mips_need_only_the_start_of_the_texture() {
        // 1024x1024 BC1 (8-byte elements) in 4 KiB blocks: the tail (from
        // 64x64 on), then 128x128 in two blocks, 256x256 in eight.
        let l = Layout::new(&Desc { block: 4, ..desc(1024, 1024, 9, 8, Swizzle::SW_4KB_S) }).unwrap();
        assert_eq!(l.bytes_from(0), l.size);
        let needs: Vec<u64> = (0..9).map(|mip| l.bytes_from(mip)).collect();
        assert!(needs.windows(2).all(|w| w[0] >= w[1]), "{needs:?}");
        assert_eq!((l.bytes_from(4), l.bytes_from(8)), (4096, 4096));
        let tiled: Vec<u8> = (0..l.size).map(|i| ((i * 7) >> 3) as u8).collect();
        for mip in 1..9 {
            let m = l.mips[mip as usize];
            let pitch = m.width as usize * 8;
            let read = |tiled: &[u8]| {
                let mut linear = vec![0; pitch * m.height as usize];
                l.detile(tiled, mip, 0, &mut linear, pitch, pitch * m.height as usize).map(|()| linear)
            };
            let len = l.bytes_from(mip) as usize;
            assert_eq!(read(&tiled[..len]), read(&tiled));
            assert_eq!(read(&tiled[..len - 1]), Err(Error::TooSmall));
        }
        // Slices each hold their chain: the whole texture.
        let l = Layout::new(&Desc { depth: 2, block: 4, ..desc(1024, 1024, 9, 8, Swizzle::SW_4KB_S) }).unwrap();
        assert_eq!(l.bytes_from(4), l.size);
    }

    #[test]
    fn depth_stencil_is_two_planes() {
        let t = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: 1920,
            height: 1080,
            depth_or_array: 1,
            mips: 1,
            format: 20,
            samples: 1,
            swizzle: Swizzle::SW_64KB_Z_X,
        })
        .unwrap();
        assert_eq!(t.planes.len(), 2);
        // 4-byte depth in 128x128 blocks, 1-byte stencil in 256x256 blocks.
        assert_eq!(t.planes[0].layout.size, 1920 * 1152 * 4);
        assert_eq!(t.planes[1].offset, t.planes[0].layout.size);
        assert_eq!(t.planes[1].layout.size, 2048 * 1280);
        assert!(!t.planes[0].layout.addressable());
    }

    #[test]
    fn texture_copies_reject_overflowing_pitches() {
        let layout = Layout::new(&desc(4, 2, 1, 4, Swizzle::LINEAR)).unwrap();
        let mut tiled = vec![0; layout.size as usize];
        let mut linear = [0; 32];
        assert_eq!(
            layout.detile(&tiled, 0, 0, &mut linear, usize::MAX, 0),
            Err(Error::TooSmall)
        );
        assert_eq!(
            layout.tile(&mut tiled, 0, 0, &linear, usize::MAX, 0),
            Err(Error::TooSmall)
        );
    }

    #[test]
    fn volume_copy_rejects_overflowing_depth_pitch() {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 3,
            ..desc(4, 2, 1, 4, Swizzle::LINEAR)
        })
        .unwrap();
        let tiled = vec![0; layout.size as usize];
        let mut linear = [0; 96];
        assert_eq!(
            layout.detile(&tiled, 0, 0, &mut linear, 16, usize::MAX),
            Err(Error::TooSmall)
        );
    }

    #[test]
    fn bad_descriptions_and_buffers_are_refused() {
        assert_eq!(
            Layout::new(&desc(0, 4, 1, 4, Swizzle::SW_4KB_S)),
            Err(Error::Invalid)
        );
        assert_eq!(
            Layout::new(&desc(4, 4, 1, 12, Swizzle::SW_4KB_S)),
            Err(Error::Invalid)
        );
        assert_eq!(
            Layout::new(&desc(4, 4, 1, 4, Swizzle(3))),
            Err(Error::Invalid)
        );
        let l = Layout::new(&desc(64, 64, 1, 4, Swizzle::SW_4KB_S)).unwrap();
        let mut out = vec![0; 64 * 64 * 4];
        assert_eq!(
            l.detile(&[0; 100], 0, 0, &mut out, 256, 0),
            Err(Error::TooSmall)
        );
        assert_eq!(l.offset(0, 64, 0, 0), Err(Error::Invalid));
    }
}
