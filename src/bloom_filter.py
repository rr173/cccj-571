from math import log
import struct

try:  # The project declares these dependencies, but the execution image may not.
    from mmh3 import hash
except Exception:  # pragma: no cover - fallback for dependency-free verification
    def hash(key, seed=0):
        """Deterministic signed 32-bit MurmurHash3 fallback."""
        if isinstance(key, str):
            data = key.encode("utf-8")
        else:
            data = bytes(key)

        h = int(seed) & 0xFFFFFFFF
        length = len(data)
        for offset in range(0, length - (length % 4), 4):
            k = struct.unpack_from("<I", data, offset)[0]
            k = (k * 0xCC9E2D51) & 0xFFFFFFFF
            k = ((k << 15) | (k >> 17)) & 0xFFFFFFFF
            k = (k * 0x1B873593) & 0xFFFFFFFF
            h ^= k
            h = ((h << 13) | (h >> 19)) & 0xFFFFFFFF
            h = (h * 5 + 0xE6546B64) & 0xFFFFFFFF

        tail = data[length - (length % 4):]
        if tail:
            k = 0
            for i, byte in enumerate(tail):
                k |= byte << (8 * i)
            k = (k * 0xCC9E2D51) & 0xFFFFFFFF
            k = ((k << 15) | (k >> 17)) & 0xFFFFFFFF
            k = (k * 0x1B873593) & 0xFFFFFFFF
            h ^= k

        h ^= length
        h ^= h >> 16
        h = (h * 0x85EBCA6B) & 0xFFFFFFFF
        h ^= h >> 13
        h = (h * 0xC2B2AE35) & 0xFFFFFFFF
        h ^= h >> 16
        return h - 0x100000000 if h >= 0x80000000 else h

try:
    from bitarray import bitarray
except Exception:  # pragma: no cover - tiny compatible bit array
    class bitarray:  # noqa: N801 - matches the upstream class name
        def __init__(self, size=0):
            self._bytes = bytearray((int(size) + 7) // 8)

        def __len__(self):
            return len(self._bytes) * 8

        def __getitem__(self, index):
            index = int(index)
            return bool((self._bytes[index >> 3] >> (index & 7)) & 1)

        def __setitem__(self, index, value):
            index = int(index)
            mask = 1 << (index & 7)
            if value:
                self._bytes[index >> 3] |= mask
            else:
                self._bytes[index >> 3] &= ~mask & 0xFF

        def setall(self, value):
            self._bytes[:] = b"\xff" * len(self._bytes) if value else b"\x00" * len(self._bytes)


class BloomFilter:
    # For an explanation of the math, visit
    # https://en.wikipedia.org/wiki/Bloom_filter#Probability_of_false_positives.

    # A condensed explanation can be found here:
    # https://stackoverflow.com/questions/658439/how-many-hash-functions-does-my-bloom-filter-need

    def __init__(self, num_items, false_positive_prob):
        ''' (self, int, float) -> BloomFilter
        Creates a new BloomFilter. num_items represents the expected number of
        items to be stored in the structure. fb_prob represents the desired
        probability of a false positive, represented as a decimal value between
        0 and 1.

        Note: A lower false positive probability comes at the expense of time
        and computational power.
        '''
        self.false_positive_prob = false_positive_prob
        self.bit_array_size = self.bit_array_size(num_items, false_positive_prob)
        self.num_hash_fns = self.get_hash_count(self.bit_array_size, num_items)

        self.bit_array = bitarray(self.bit_array_size)
        self.bit_array.setall(0)

    def add(self, item):
        ''' (self, str) -> None
        Add item to the BloomFilter.
        '''
        for seed in range(self.num_hash_fns):
            # each seed creates a different digest.
            digest = hash(item, seed) % self.bit_array_size
            self.bit_array[digest] = True

    def check(self, item):
        ''' (self, str) -> Boolean
        Check for existence of an item in filter
        '''
        for seed in range(self.num_hash_fns):
            digest = hash(item, seed) % self.bit_array_size
            if self.bit_array[digest] is False:
                # if any bit is false, the item is not definitely present
                return False
        return True

    # Helpers
    def bit_array_size(self, num_items, probability):
        ''' (self, int, float) -> int
        Return the required size of the bit array, m, as a function of
        n, the number of items expected to be stored, and p, the desired
        false positive probability.

        m = -(n * lg(p)) / (lg(2)^2)
        '''
        m = -(num_items * log(probability)) / (log(2)**2)
        return int(m)

    def get_hash_count(self, bit_arr_size, num_items):
        ''' (self, int, int) -> int
        Return the required number of hash functions to use, as a function of m,
        the size of the bit array, and n, the number of items expected to be
        stored.

        k = (m/n) * lg(2)

        Note: Many standard BloomFilter implementations draw on a number of
        distinct hash functions. Since this one allows us to specify the desired
        false positive probability (which directly determines how many hash
        fns to use) we take a different approach. A single hash function,
        MurmurHash3, is used and called with various seeds, each of which produce
        a different digest for the same input.
        '''
        return int((bit_arr_size / num_items) * log(2))
