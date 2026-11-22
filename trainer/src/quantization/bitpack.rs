//! Bit-packing of quantized integers into the `.mpk` checkpoint payload.
//!
//! | format | layout                                                        |
//! |--------|---------------------------------------------------------------|
//! | INT8   | 1 value per byte, two's complement                            |
//! | INT4   | 2 values per byte, 4-bit codes `q + 7` in `[0, 14]`           |
//! | INT2   | 4 values per byte, 2-bit codes `q + 1` in `[0, 2]`            |
//!
//! Sub-byte codes are offset to be non-negative and the first value of a byte
//! occupies its lowest bits. A trailing partial byte is zero-padded, so the
//! decoder needs the value count. `notebooks/benchmark_data.py` implements the
//! same layout to read the checkpoints.

use super::IntFormat;

/// Number of bytes [`pack_values`] produces for `count` values.
pub fn packed_len(count: usize, format: IntFormat) -> usize {
    (count * format.bits() as usize).div_ceil(8)
}

/// Packs integers from `[-q_max, q_max]` into bytes.
pub fn pack_values(values: &[i8], format: IntFormat) -> Vec<u8> {
    let bits = format.bits();
    if bits == 8 {
        return values.iter().map(|&q| q as u8).collect();
    }
    let per_byte = (8 / bits) as usize;
    let offset = format.q_max() as i16;
    values
        .chunks(per_byte)
        .map(|chunk| {
            chunk.iter().enumerate().fold(0u8, |byte, (j, &q)| {
                let code = (q as i16 + offset) as u8;
                byte | (code << (j as u32 * bits))
            })
        })
        .collect()
}

/// Inverse of [`pack_values`]; `count` is the number of values originally packed.
pub fn unpack_values(packed: &[u8], format: IntFormat, count: usize) -> Vec<i8> {
    let bits = format.bits();
    if bits == 8 {
        return packed.iter().take(count).map(|&b| b as i8).collect();
    }
    let per_byte = (8 / bits) as usize;
    let mask = (1u16 << bits) as u8 - 1;
    let offset = format.q_max() as i16;
    (0..count)
        .map(|i| {
            let code = (packed[i / per_byte] >> ((i % per_byte) as u32 * bits)) & mask;
            (code as i16 - offset) as i8
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int8_is_one_twos_complement_byte_per_value() {
        let values = [-127, -1, 0, 1, 127];
        let packed = pack_values(&values, IntFormat::INT8);

        assert_eq!(packed, [0x81, 0xFF, 0x00, 0x01, 0x7F]);
        assert_eq!(
            unpack_values(&packed, IntFormat::INT8, values.len()),
            values
        );
    }

    #[test]
    fn int4_packs_two_values_per_byte_low_nibble_first() {
        // Codes q + 7: -7 -> 0x0, 7 -> 0xE, 0 -> 0x7, 1 -> 0x8.
        assert_eq!(pack_values(&[-7, 7], IntFormat::INT4), [0xE0]);
        assert_eq!(pack_values(&[7, -7], IntFormat::INT4), [0x0E]);
        assert_eq!(pack_values(&[0, 1, -7, 7], IntFormat::INT4), [0x87, 0xE0]);
    }

    #[test]
    fn int2_packs_four_values_per_byte_lowest_bits_first() {
        // Codes q + 1: -1 -> 0b00, 0 -> 0b01, 1 -> 0b10.
        // [-1, 0, 1, 1] -> 0b10_10_01_00 = 164.
        assert_eq!(pack_values(&[-1, 0, 1, 1], IntFormat::INT2), [164]);
        assert_eq!(
            pack_values(&[1, 0, 0, -1], IntFormat::INT2),
            [0b00_01_01_10]
        );
    }

    #[test]
    fn trailing_partial_byte_is_zero_padded() {
        // The missing high nibble stays 0, which is not the code of value 0 (0x7).
        assert_eq!(pack_values(&[0, 1, 7], IntFormat::INT4), [0x87, 0x0E]);
        assert_eq!(
            pack_values(&[1, 1, 1, 1, 1], IntFormat::INT2),
            [0b10_10_10_10, 0b10]
        );

        assert_eq!(unpack_values(&[0x87, 0x0E], IntFormat::INT4, 3), [0, 1, 7]);
    }

    #[test]
    fn packed_len_is_the_ceiling_of_the_bit_count() {
        assert_eq!(packed_len(5, IntFormat::INT8), 5);
        assert_eq!(packed_len(5, IntFormat::INT4), 3);
        assert_eq!(packed_len(5, IntFormat::INT2), 2);
        assert_eq!(packed_len(0, IntFormat::INT2), 0);
        // linear1 of TeacherCNN: 4608 * 512 weights.
        assert_eq!(packed_len(2_359_296, IntFormat::INT4), 1_179_648);
        assert_eq!(packed_len(2_359_296, IntFormat::INT2), 589_824);
    }

    #[test]
    fn every_format_round_trips_its_whole_range() {
        for format in [IntFormat::INT8, IntFormat::INT4, IntFormat::INT2] {
            let q_max = format.q_max() as i8;
            // 45 (INT4) and 9 (INT2) values end in a partial byte.
            let values: Vec<i8> = (0..3).flat_map(|_| -q_max..=q_max).collect();

            let packed = pack_values(&values, format);
            assert_eq!(packed.len(), packed_len(values.len(), format));
            assert_eq!(unpack_values(&packed, format, values.len()), values);
        }
    }
}
