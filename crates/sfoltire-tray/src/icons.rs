//! Built-in 32×32 RGBA tray badge: a rounded blue tile with a white "S" and a
//! coloured status dot. Swap `badge_rgba` for an `.ico` asset later if wanted.

use crate::health::Health;

pub const ICON_SIZE: u32 = 32;

const BG: [u8; 4] = [28, 52, 96, 255];
const BG_EDGE: [u8; 4] = [64, 104, 168, 255];
const LETTER: [u8; 4] = [246, 249, 253, 255];

/// 5×7 bitmap font glyph.
const GLYPH_S: [&str; 7] = [
    "01110", "10000", "10000", "01110", "00001", "00001", "01110",
];

fn put(px: &mut [u8], x: i32, y: i32, rgba: [u8; 4]) {
    if !(0..ICON_SIZE as i32).contains(&x) || !(0..ICON_SIZE as i32).contains(&y) {
        return;
    }
    let idx = ((y as u32 * ICON_SIZE + x as u32) * 4) as usize;
    px[idx..idx + 4].copy_from_slice(&rgba);
}

fn inside_rounded(x: i32, y: i32) -> bool {
    let max = ICON_SIZE as i32 - 1;
    let radius = 6;
    let cx = x.clamp(radius, max - radius);
    let cy = y.clamp(radius, max - radius);
    let dx = x - cx;
    let dy = y - cy;
    dx * dx + dy * dy <= radius * radius
}

/// Generate the icon pixels for a status colour.
pub fn badge_rgba(health: Health) -> Vec<u8> {
    let mut px = vec![0u8; (ICON_SIZE * ICON_SIZE * 4) as usize];

    for y in 0..ICON_SIZE as i32 {
        for x in 0..ICON_SIZE as i32 {
            if inside_rounded(x, y) {
                let edge = !inside_rounded(x - 1, y)
                    || !inside_rounded(x + 1, y)
                    || !inside_rounded(x, y - 1)
                    || !inside_rounded(x, y + 1);
                put(&mut px, x, y, if edge { BG_EDGE } else { BG });
            }
        }
    }

    // "S" scaled 3× (15×21 px), centred slightly left of the status dot.
    let scale = 3;
    let origin_x = 6;
    let origin_y = 3;
    for (row, bits) in GLYPH_S.iter().enumerate() {
        for (col, bit) in bits.chars().enumerate() {
            if bit == '1' {
                for dy in 0..scale {
                    for dx in 0..scale {
                        put(
                            &mut px,
                            origin_x + col as i32 * scale + dx,
                            origin_y + row as i32 * scale + dy,
                            LETTER,
                        );
                    }
                }
            }
        }
    }

    // Status dot, bottom-right.
    let dot = health.dot_rgb();
    let rgba = [dot[0], dot[1], dot[2], 255];
    let (cx, cy, radius) = (23, 23, 5);
    for y in (cy - radius)..=(cy + radius) {
        for x in (cx - radius)..=(cx + radius) {
            let dx = x - cx;
            let dy = y - cy;
            if dx * dx + dy * dy <= radius * radius {
                put(&mut px, x, y, rgba);
            }
        }
    }

    px
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pixel(px: &[u8], x: u32, y: u32) -> [u8; 4] {
        let idx = ((y * ICON_SIZE + x) * 4) as usize;
        [px[idx], px[idx + 1], px[idx + 2], px[idx + 3]]
    }

    #[test]
    fn icon_is_32x32_rgba_with_transparent_corners() {
        let px = badge_rgba(Health::Green);
        assert_eq!(px.len(), (ICON_SIZE * ICON_SIZE * 4) as usize);
        assert_eq!(pixel(&px, 0, 0)[3], 0);
        assert_eq!(pixel(&px, ICON_SIZE - 1, 0)[3], 0);
    }

    #[test]
    fn status_dot_uses_the_health_colour() {
        let green = badge_rgba(Health::Green);
        let red = badge_rgba(Health::Red);
        let expected_green = Health::Green.dot_rgb();
        let expected_red = Health::Red.dot_rgb();
        assert_eq!(
            pixel(&green, 23, 23),
            [expected_green[0], expected_green[1], expected_green[2], 255]
        );
        assert_eq!(
            pixel(&red, 23, 23),
            [expected_red[0], expected_red[1], expected_red[2], 255]
        );
        assert_ne!(&green[..], &red[..]);
    }

    #[test]
    fn letter_is_drawn_white() {
        let px = badge_rgba(Health::Amber);
        assert!((0..ICON_SIZE).any(|y| (0..ICON_SIZE).any(|x| pixel(&px, x, y) == LETTER)));
    }
}
