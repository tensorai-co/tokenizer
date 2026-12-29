use std::hash::BuildHasher;

use hashbrown::{DefaultHashBuilder, HashTable};

/// The list of tokens, to find them by their bytes.
///
/// All bytes are in one place, and the table only has their positions. This is faster to
/// build and smaller than one piece of memory for each token.
#[derive(Default)]
pub(crate) struct Vocab {
    bytes: Vec<u8>,
    entries: Vec<Entry>,
    table: HashTable<u32>,
    hasher: DefaultHashBuilder,
}

struct Entry {
    start: u32,
    end: u32,
    id: u32,
}

impl Vocab {
    pub fn with_capacity(count: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(count * 7),
            entries: Vec::with_capacity(count),
            table: HashTable::with_capacity(count),
            hasher: DefaultHashBuilder::default(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// If the token is already there, it gets the new number.
    pub fn insert(&mut self, token: &[u8], id: u32) {
        if let Some(entry) = self.find(token) {
            self.entries[entry].id = id;
            return;
        }
        let start = self.bytes.len() as u32;
        self.bytes.extend_from_slice(token);
        self.entries.push(Entry {
            start,
            end: self.bytes.len() as u32,
            id,
        });
        let Self {
            bytes,
            entries,
            table,
            hasher,
        } = self;
        let hash = hasher.hash_one(token);
        table.insert_unique(hash, entries.len() as u32 - 1, |entry| {
            hasher.hash_one(slice(bytes, &entries[*entry as usize]))
        });
    }

    /// The position in the list
    pub fn find(&self, token: &[u8]) -> Option<usize> {
        let hash = self.hasher.hash_one(token);
        let same = |entry: &u32| slice(&self.bytes, &self.entries[*entry as usize]) == token;
        self.table.find(hash, same).map(|entry| *entry as usize)
    }

    pub fn id(&self, entry: usize) -> u32 {
        self.entries[entry].id
    }

    pub fn get(&self, token: &[u8]) -> Option<u32> {
        self.find(token).map(|entry| self.id(entry))
    }

    pub fn token(&self, entry: usize) -> &[u8] {
        slice(&self.bytes, &self.entries[entry])
    }

    /// Text can no longer become one of these tokens.
    pub fn remove(&mut self, token: &[u8]) {
        let hash = self.hasher.hash_one(token);
        let same = |entry: &u32| slice(&self.bytes, &self.entries[*entry as usize]) == token;
        if let Ok(entry) = self.table.find_entry(hash, same) {
            entry.remove();
        }
    }

    /// The positions of all tokens that text can become
    pub fn entries(&self) -> impl Iterator<Item = usize> + '_ {
        self.table.iter().map(|entry| *entry as usize)
    }
}

fn slice<'a>(bytes: &'a [u8], entry: &Entry) -> &'a [u8] {
    &bytes[entry.start as usize..entry.end as usize]
}
