//! GPT-2 writes each byte as a visible character, and many files still do. The word
//! ` the` is `Ġthe` there.

const COUNT: usize = 324;

const CHARS: [char; 256] = chars();
const BYTES: [Option<u8>; COUNT] = bytes();

const fn chars() -> [char; 256] {
    let mut chars = ['\0'; 256];
    let mut byte = 0;
    let mut next = 256;
    while byte < 256 {
        // Visible characters in Latin-1 stay as they are. The others get new ones.
        let visible = matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
        let code = if visible { byte } else { next };
        chars[byte as usize] = match char::from_u32(code) {
            Some(char) => char,
            None => panic!(),
        };
        if !visible {
            next += 1;
        }
        byte += 1;
    }
    chars
}

const fn bytes() -> [Option<u8>; COUNT] {
    let mut bytes = [None; COUNT];
    let mut byte = 0;
    while byte < 256 {
        bytes[CHARS[byte] as usize] = Some(byte as u8);
        byte += 1;
    }
    bytes
}

pub(crate) fn to_char(byte: u8) -> char {
    CHARS[byte as usize]
}

pub(crate) fn to_byte(char: char) -> Option<u8> {
    BYTES.get(char as usize).copied().flatten()
}

/// Replaces what is in `bytes`. `false` if a character does not stand for a byte.
pub(crate) fn decode(text: &str, bytes: &mut Vec<u8>) -> bool {
    bytes.clear();
    text.chars()
        .all(|char| to_byte(char).map(|byte| bytes.push(byte)).is_some())
}
