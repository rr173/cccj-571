# LSMTree

## Dependencies

You'll need python3 in order to run this code.

## Project use and description

This project is a simple key-value store database, implemented as a single-threaded LSM-Tree.

You can run the database on your system by checking out the code and invoking `python main.py`. The program will create csv files on disk in a directory called 'segments'. Metadata and a write-ahead-log are maintained in this directory on top of Sorted String Tables. These contain the persisted records. Tests and benchmark code use their own directories.

Similarly, you can port the project into your own code and create an instance of the LSMTree. The index sparsity, memtable threshold and bloom filter parameters can be configured through the folling methods:

```
    set_threshold(threshold)
    set_sparsity_factor(factor)
    def set_bloom_filter_num_items(num_items)
    def set_bloom_filter_false_pos_prob(probability)
```

Once those are configured, you can interface the DB with the following two commands:

```
    db_set(key, value)
    db_get(key)
```

The details are explained below.

## About

The DB is an implementation of a Log Structured Merge Tree (LSMTree). It uses the [augmented log](https://github.com/chrislessard/augmented_log) as its basis, making one key change: it guarantees that segments are sorted by key. It also provides various optimizations to help with reads.

### Main operations

The two primary operations are those used for the storing and retrieval of key value pairs: `db_set` and `db_get`. They store and retrieve key values pairs. If a key's value is overwritten, the most recent value is always read back. They have been modified to make reads quicker and to make the application more resilient in the face of system failure.

### Memtable

One of the main data structures in the LSM-Tree is the Memtable. This is an in-memory RedBlack tree (i.e. an balanced binary search tree) of nodes containing key-value pairs. When writes or reads come in, they always start with the memtable. When it grows past a threshold number of bytes in size, the keys are written in order to a new Sorted String Table (SSTable) segment on disk. This is done to avoid overloading memory. By default, the threshold is set to a megabyte.

Thanks to [stanislavkozlovski](https://github.com/stanislavkozlovski/Red-Black-Tree/blob/master/rb_tree.py) for the tree implementation. I've augmented it and the test suite to support:

- The storage of keys and values (for writes/reads), offsets and segment names (for the index) in nodes
- The ability to update nodes in the tree in place, rather than storing duplicate keys
- An inorder traversal algorithm

### AppendLog

Since the memtable isn't persistent, each write that comes in is also written to an append log on disk. If the system crashes, the log is used to restore the memtable. The AppendLog is a singleton pattern than returns a single filestream pointer to this file, to avoid the expense of opening a new pointer on each write. This has some implications for the tests, since the same instance will persist through each one. The clear() method has been introduced to address this, and to allow the same filestream to be used when the WAL needs to be re-initialized.

### Index

Another RedBlack tree is kept in memory and used as a sparse index. The DB's sparsity factor can be chose by the user, and is used to decide how often a record should be written to the index when they are flushed to disk. The calculation is `frequency = threshold / sparsity_factor`, a higher value of sparsity_factor leads to a denser index. Since the RedBlack tree support floor and ciel lookups, the index can be leveraged to find regions of disk where a key is likely to be found.

### Bloom Filter

Misses on reads are very expensive: the system has to check the memtable, then check every segment on disk only to find that the key isn't there. As the number of segments grows, these misses become too expensive. 

To avoid this pain, a Bloom Filter has been added to the DB. Keys are written to it when they are flushed to disk. This in turn allows the system to check if an incoming read key definitely isn't stored, at which point None is immediately returned. This can make the cost of a miss extremely cheap. There is a chance of developing a false positive, but if the system's expected load and desired false-positive probability is known ahead of time, this will happen infrequently. 

Two methods are used for the Bloom Filter's configuration:

- `set_bloom_filter_num_items`: Set the expected load for the system
- `set_bloom_filter_false_pos_prob`: Set the desired probability of generating a false positive

Note that a low probability will affect write performace, since it makes the BloomFilter's add() operation more expensive. Each of these parameters are needed to generate the bloom filter, so when one changes the entire structure is re-initialized.

### Compaction algorithm

This project does not use the standard compaction algorithm for LSM-Trees. This is mainly due to the fact that the memtable in this project is updated in place, so when it is flushed to disk there is already the guarantee every line in the SSTable will contain a unique key. 

This makes the compaction of individual SSTables on disk redundant. With that said, it is still possible for the same key to be written to multiple different SSTables. To deal with this, the system introduces a new compaction algorithm to reclaim disk space:

1. The compaction algorithm runs right before the memtable is flushed to disk.
2. The algorithm traverses the memtable, using the bloom filter to calculate a set of nodes that are probably already on disk*
3. It parses each segment on disk line by line, dropping records who's that appear in the set

\* Note that keys in the memtable are only written to the bloom filter when they are written to disk.

Once this is over, the memtable can be flushed to a new segment on disk and the keys added to the bloom filter.

By doing this, we largely avoid spending unecessary time doing disk IO for keys that definitely aren't on disk. If the Bloom Filter is properly configured, the probability of a false positive is kept fairly low.

## Testing

Invoke any of:

- `python3 -m unittest test.lsm_tree_tests` (the main test suite)
- `python3 -m unittest test.red_black_tree_tests`
- `python3 -m unittest test.bloom_filter_tests`

## Benchmarking

Invoke `python3 benchmarks/write_benchmark.py` and `python3 benchmarks/read_benchmark.py`

## Notes

Here are some places where this database could be improved:

### Multithreading

The last big hurdle for this project is to parellalize it. The main goal here would be to create dedicated threads for reading, writing and flushing/compaction. 

The first good move would be to trigger the compaction algorithm in a background thread so that writes aren't blocked waiting for it. This problem is especially pressing since the time needed to perform compaction scales with the number of bytes stored on disk. By moving flushing to a background process, the write benchmarks could see a speedup as well, however we always flush a constant amount of data to disk, the net benefit is slightly less and so the optimization should be made after.

The main challenge in parallelizing the app would lie in protecting shared resources. This would include the memtable (we need to be able to read from it while it is being flushed to disk) and the AppendLog (only one writer thread should be able to use it at a time) among other things. For flushing and compaction, we would need to take great care to make sure that reads and writes can still access segments as needed even while they are being modified.

### Testing framework

Unnittest is a bit basic and the tests contain a lot of redundancy. It would be better to spend more time improving code reuse in the tests, or to find a more complete testing **framework**. It would also be nice to see if there isn't a better way to test disk operations. A quick fix would be to extract common logic for groups of tests into functions that can be run as more granular setup/teardown.

### IO connections

The append only log requires that every write to the memtable automatically be added to a write-ahead-log on disk. In a naive approach, this involves opening a new file IO stream for each write, which is extremely expensive and seriously detracts from the performance of the database. Even when using a single file stream pointer, I've noticed that the write benchmarks take a significant hit. It would be good to see if there isn't any other way to speed this operation up, or at least take the load of a writes by spawning another thread.

## Tape transcription scheduler

The repository also contains the acceptance-oriented tape scheduling layer required by the archive scenario:

- `src/lsm_store.py`: a dependency-free, thread-safe LSM key-value store with a checksummed framed WAL, sorted memtable, atomic SSTable flushes, manifest recovery, and streaming merge/compaction.
- `src/tape_scheduler.py`: the transactional reservation/cancellation service and immutable read transactions.
- `test/tape_scheduler_acceptance.py`: the complete acceptance suite, including concurrent capacity races, snapshot isolation, paused merge I/O, and subprocess crash recovery.
- `test/tape_crash_worker.py`: deterministic child-process crash points for partial WAL writes, complete-but-unanswered WAL records, and interrupted merges.

The scheduler stores each whole booking as one LSM key (`tape:reservation:<id>`). Its WAL frame therefore contains all contiguous slots and the bandwidth in one durable record. Constraint validation and state publication happen under one process-wide commit lock, so concurrent bookings are serialized and the controller/drive checks are atomic.

### Basic API

```python
from src.tape_scheduler import TapeScheduler

db = TapeScheduler("/var/lib/tape-archive")
db.configure_controller(
    "C1",
    capacity_mbps=400,
    drive_ids=["D1", "D2"],
)

# One integer slot, or a contiguous range, plus positive integer bandwidth.
result = db.reserve("BOOK-001", "D1", start_slot=4, end_slot=4, bandwidth=250)
if result.accepted:
    booking = result.reservation
else:
    # Codes include DUPLICATE_RESERVATION_ID, DRIVE_OCCUPIED,
    # BANDWIDTH_INSUFFICIENT, UNKNOWN_DRIVE, and INVALID_ARGUMENT.
    print(result.code, result.details)

# Equivalent positional forms:
db.reserve("BOOK-002", "D2", 4, 250)
db.reserve("BOOK-003", "D1", [7, 8, 9], 100)
db.reserve("BOOK-004", "D2", 7, 9, 100)

# A read transaction is bound to the committed state at open time.
tx = db.begin_read_transaction()
print(tx.reservation_status("BOOK-001"))      # "active" / "cancelled" / None
print(tx.controller_bandwidth("C1", 4))       # reserved MB/s at slot 4
tx.close()

db.cancel("BOOK-001")
db.close()
```

`reserve(..., strict=True)` raises `DuplicateReservationError`, `DriveOccupiedError`, or `BandwidthExceededError`; the default result object is preferred for acceptance checks because it preserves the distinct rejection codes. ID records are retained forever, including cancelled IDs, and a used ID can never create a new booking.

The original `LSMTree.db_set`/`db_get` API remains available and its tests pass. The Bloom filter and append log now include small standard-library fallbacks so the scheduler and tests can run even when the declared `mmh3`/`bitarray` packages are not installed.

### Device-state rehearsal branches

Ordinary `db_set`/`db_get` calls still operate on the main library. On top of
them, the scheduler can create named, isolated rehearsal views of the whole
`device/` key space (ordinary string keys and string values; scheduling records
and all other keys are out of scope):

```python
from src.tape_scheduler import TapeScheduler, DuplicateBranchError

db = TapeScheduler("/var/lib/tape-archive")
db.db_set("device/reader-07", "needs-calibration")

# Snapshot every committed device/ value at one commit point.  The baseline
# covers values written before branch support was enabled and copies no
# values: it references the main library's immutable SSTables.
branch = db.create_device_branch("rehearsal")      # alias: db.branch(name)

branch.put("device/reader-07", "available")
branch.get("device/reader-07")                     # "available"
db.db_get("device/reader-07")                      # "needs-calibration"

# A read-only transaction over either view is fixed at open time.
main_tx = db.begin_device_read_transaction()
branch_tx = branch.begin_read_transaction()
main_tx.get_many(["device/reader-07", "device/reader-08"])

db.close()

# Reopening the same directory by name keeps every branch and its baseline.
reopened = TapeScheduler("/var/lib/tape-archive")
reopened.get_device_branch("rehearsal").get("device/reader-07")  # "available"
```

Names are unique: creating an existing name raises `DuplicateBranchError` and
leaves the existing branch untouched. Branches are always derived from the main
library, never from another branch. `get_device_branch` raises
`BranchNotFoundError` for unknown names, and `list_device_branches` enumerates
them.

Isolation and recovery guarantees:

- Every branch sees exactly the main library's committed `device/` state at
  creation. Later writes to the main library are frozen into each live
  branch's baseline on first touch, so neither side can alter the other.
- Branch writes, main writes, and branch reads are serialized per commit; a
  read transaction keeps the multi-key snapshot it opened with.
- Branch data lives in `device-branches/<name>/` inside the same library
  directory, with its own checksummed WAL. Torn writes are discarded, complete
  records are replayed, and a `branch.json` file written last makes creation
  atomic.
- Merging the main library retargets branch baselines to the merged SSTable and
  keeps old baseline files until no branch references them. Space use is
  therefore proportional to *written* data, not to the library size: creating a
  branch over 64 x 512 KiB values costs no value bytes, and the two-branch
  scenario adds about 1.5 MiB versus a plain merged library.

`test/device_branch_acceptance.py` covers isolation, duplicate-name handling,
read transactions, paused merge I/O, subprocess crash recovery, and the 8 MiB
footprint bound; `test/device_branch_crash_worker.py` provides the crash
points.

### Online backup and offline restore

The successor machine never sees the live library directory — it only
receives a backup disk.  The scheduler can therefore register a whole-library
recovery point while the library keeps serving writes, and rebuild a fully
usable library from that disk into an empty directory:

```python
from src.tape_scheduler import TapeScheduler

db = TapeScheduler("/var/lib/tape-archive")

# Registration captures one committed point and returns at once; the copy to
# the backup disk continues on a background thread.  Writes committed after
# this call returns are never part of this recovery point.
job = db.register_backup("shift-a", "/mnt/backup-disk")
job.wait()                         # optional: poll status instead
db.backup_status("shift-a", "/mnt/backup-disk")   # "pending" / "complete"

# On the handover machine, the backup directory alone is enough.  The target
# must be an empty directory; the result is an ordinary open scheduler.
successor = TapeScheduler.restore_backup(
    "shift-a", "/mnt/backup-disk", "/var/lib/tape-archive",
)
```

What one recovery point contains, all fixed at the same committed state:

- the controller/drive configuration;
- every reservation, including cancelled IDs and their status at the point;
- ordinary key/value data; and
- every named rehearsal branch, its baseline and its private writes.

Guarantees and layout:

- Registration only holds the commit locks long enough to flush each store
  (moving the memtable into immutable, protected SSTables) and capture the
  live segment lists.  All backup-disk I/O runs afterwards without those
  locks, so a stalled backup disk never blocks a reservation or a main/branch
  device write, and a library merge paused in disk I/O never blocks
  registration.
- The backup disk is a content-addressed object store (`objects/`) plus one
  directory per backup (`backups/<name>/`).  SSTables are stored one JSON
  line per object, so unchanged records are shared byte-for-byte between
  recovery points.  In the representative scenario (96 x 256 KiB
  incompressible transcripts, two equal-length replacements, one
  cancellation, and a live LSM merge between registrations) the second
  completed backup adds about 0.5 MiB, comfortably inside the 2 MiB budget.
- A backup is published only once every object and the checksummed manifest
  are durable and a completion marker is renamed into place.  A process
  killed mid-copy leaves the old backups restorable, the half backup
  unrestorable (no completion marker), and its name retryable — retrying
  removes the stale staging directory but reuses every shared object.
- Two completed names never overwrite each other; reusing a completed name
  raises `DuplicateBackupError`.  Restore verifies every referenced object's
  SHA-256 before writing anything into the target and refuses a non-empty
  target, so a failed restore never leaves a partial library.
- A torn WAL tail is discarded on recovery as before, so a backup registered
  after such a crash can never contain the partially written record.

`test/backup_acceptance.py` covers the immediate-return registration,
point-in-time consistency across every view, post-registration write
exclusion, the two-generation 2 MiB footprint bound, independent restores
with the live disk removed, merge/backup-disk stall independence, and
subprocess crash recovery; `test/backup_crash_worker.py` provides the crash
points.

### Proof groups: prefix-scoped transcript acknowledgement

The ordinary `db_set`/`db_get` interface also supports named **proof groups**
so several proof-reading shifts can track the same overlapping transcript
prefixes independently.  Each group registers a unique name against a key
prefix that must start with `proof/`; prefixes may overlap.  At registration
every currently committed matching key/value becomes the group's initial
signed baseline, and every later matching ordinary write — including brand new
keys and repeated writes of identical content — becomes one submission in a
single process-wide commit order.  Writes committed before a group registers
are never delivered to it.

```python
from src.tape_scheduler import TapeScheduler

db = TapeScheduler("/var/lib/tape-archive")
total = db.register_proof_group("total", "proof/")
east = db.register_proof_group("east", "proof/east/")
room = db.register_proof_group("room", "proof/east/1/")

# Every ordinary write returns its unique, stable commit id.  The same id is
# observed by every matching group and never changes across merges/reopens.
commit_id = db.db_set("proof/east/1/a", "full transcript text")

# A read transaction is fixed at one committed point.
with east.begin_read_transaction() as tx:
    tx.get_baseline("proof/east/1/a")   # signed text; None until acknowledged
    batch = tx.claim(10)                 # earliest N pending, never advances

# Sign a claimed batch.  It only takes effect while it is still the exact head
# of the group's pending list; a wrong group, duplicate, reordered or stale
# batch is rejected and moves nothing.
result = east.ack(batch)
result.accepted            # only one of two competing head batches can win
result.remaining_commit_ids
```

Guarantees and storage model:

- Registration, ordinary writes and acknowledgements are serialized into one
  commit sequence, each persisted as one checksummed WAL frame carrying its
  commit id.  A claim never advances progress; acknowledgement is optimistic
  and only succeeds while the batch is still the queue head, so two shifts
  signing different-length batches from the same start cannot both succeed.
- Each group keeps its own signed baseline and pending submission list.  A new
  key is invisible to a group's baseline until that group signs it.  Read
  transactions snapshot both structures at open time, so transactions opened
  before and after an acknowledgement each keep their own view.
- Group metadata (`groups.json`) stores only baseline/pending *sequence
  references*, never copies of transcript values.  A merge garbage-collects
  every version that is not a current value, a signed baseline, or a pending
  submission for some group, so disk space is reclaimed even while groups stay
  offline.  In the 32×256 KiB east + 64×256 KiB west scenario the library
  stays under 11 MiB while two groups are offline and under 3 MiB once every
  group has signed, against 24 MiB of written data.
- Reads, new submissions and acknowledgements complete while a background
  merge's disk I/O is paused, because merge I/O never holds the commit lock.
  A torn WAL tail (partial submission or acknowledgement) is discarded; a
  complete-but-unanswered frame may apply as a whole; an interrupted merge
  leaves the previous segments live, and reopening reconstructs current
  values, baselines and pending lists from one consistent commit history.
- Groups are part of whole-library backups and survive restore.

`test/proof_group_acceptance.py` covers baseline/queue semantics, overlapping
prefixes, optimistic batch races, snapshot isolation, the paused-merge
guarantee, the 11 MiB/3 MiB footprint bounds with offline groups, backup
restore, and subprocess crash recovery; `test/proof_group_crash_worker.py`
provides the crash points.

### Acceptance verification

Run the full tape acceptance suite directly:

```bash
python3 -I test/tape_scheduler_acceptance.py
python3 -I test/device_branch_acceptance.py
python3 -I test/backup_acceptance.py
python3 -I test/proof_group_acceptance.py
```

Or run it with unittest alongside the original suites:

```bash
PYTHONPATH=/workspace python3 -m unittest \
  test.backup_acceptance \
  test.tape_scheduler_acceptance \
  test.device_branch_acceptance \
  test.proof_group_acceptance \
  test.lsm_tree_tests \
  test.bloom_filter_tests \
  test.red_black_tree_tests \
  test.append_log_tests
```

The crash tests launch child processes and verify that:

- a partially written WAL frame is discarded and reserves nothing;
- a complete WAL record written before acknowledgement is recovered as one whole booking;
- an interrupted merge leaves the previous segments and confirmed state usable;
- configuration, confirmed bookings, cancellations, and ordinary key/value data survive reopening; and
- new bookings and merges work after recovery.

