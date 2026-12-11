# cocalc

cocalc computes the persistent homology of 3D grayscale images (voxel volumes)
with low memory and time usage. It can optionally use the discrete Morse
preprocessing of [Cubicle](https://bitbucket.org/hubwag/cubicle), via a patch
included here.

## Contents

| File | What it is |
|---|---|
| `cocalc.cpp` | the program (a single C++ file) |
| `cubicle-dumpmorse.patch` | patch for Cubicle, for the optional Cubicle preprocessing |

## Requirements

- a C++17 compiler with OpenMP support (e.g. `g++`). Tested on Linux; other
  POSIX systems such as macOS should work with an OpenMP-capable compiler, but
  are untested.
- only for Cubicle preprocessing: `git` and `cmake`

## Build

```sh
g++ -std=c++17 -O2 -fopenmp -o cocalc cocalc.cpp
```

## Input and output

**Input:** a raw binary volume with no header, stored as a C array `[Z][Y][X]`
(x varies fastest). Voxels are `uint8` by default, or little-endian `uint16`
with `COCALC_U16=1`. The volume is processed in slabs along `Z`, the
slowest-varying axis. For [Open SciVis](https://klacansky.com/open-scivis-datasets/)
files, named `name_WxHxD_uintN.raw`, that means `Z Y X = D H W`.

**Filtration:** voxels are the 3-cells, and every lower-dimensional cell gets
the minimum value of the voxels it touches (T-construction, sublevel sets).
Add `-s` for superlevel sets.

**Output:** the persistence pairs go to stdout, one per line:

```
dim birth death
```

Only finite pairs with `birth < death` are listed; infinite classes and
zero-length pairs are omitted. With `-s` the values are negated (the superlevel
filtration of `v` is the sublevel filtration of `-v`). A short summary (pair
count, time, peak memory) goes to stderr.

## Running without Cubicle

```sh
OMP_NUM_THREADS=8 ./cocalc volume.raw Z Y X 4 > pairs.txt
```

Arguments: `volume.raw Z Y X h [-s]`, where `h` is the slab height in voxels
(4 is a good default).

Environment variables:

| Variable | Effect |
|---|---|
| `COCALC_U16=1` | read `uint16` voxels instead of `uint8` |
| `OMP_NUM_THREADS=n` | number of slabs processed in parallel. Memory grows with it. |
| `PIECES_PER_MERGE=k` | how many neighbouring pieces are merged at once (default 2) |

cocalc writes intermediate results to temporary files (in `/tmp` on Linux), so
that needs some free space.

Example, for an Open SciVis volume:

```sh
OMP_NUM_THREADS=8 ./cocalc kingsnake_1024x1024x795_uint8.raw 795 1024 1024 4 > pairs.txt
```

With Cubicle's preprocessing (next section), cocalc works on a much smaller
complex per slab, which usually makes it faster and leaner.

## Running with Cubicle preprocessing

Cubicle computes the Morse complex of each slab and writes it to files, and
cocalc computes the persistent homology from those. First build the patched
Cubicle (see the next section).

**1. Cubicle: per-slab Morse complexes**

```sh
cubicle/build/Cubicle -f volume.raw -s "Z Y X" -p 8 --dumpmorse
```

- Use `cubicle/build/Cubicle16` for `uint16` volumes.
- This writes `volume.raw_morse_<i>.cells` and `.rels` (one pair per slab)
  next to the input file. For volumes with billions of voxels these can take
  tens of GB. When every slab is written, it also writes
  `volume.raw_morse_info.txt` with the slab layout (`Z Y X slab_height
  num_slabs`), which cocalc needs.
- Always pass `-s` explicitly, slowest axis first (`Z Y X`). Cubicle can also
  read the size from the filename, but in the order it is written, and Open
  SciVis names are written `W×H×D`, which is the wrong order for non-cubic volumes.
- `-c <n>` sets the approximate number of slabs: Cubicle makes them ⌊Z/n⌋
  slices thick (at least 2), so there can be a few more than `n`. By default
  `n` is ⌊Z/4⌋, so slabs are at least 4 slices thick. For `Z < 4` that makes
  `n` zero and Cubicle crashes, so pass `-c 1`.
- Cubicle leaves scratch and log files (`stxxl_disk.tmp`, `stxxl.log`,
  `stxxl.errlog`, `cubicle_log.txt`, `configs_3.txt`) in the current
  directory, so run it from a directory with free disk space.

**2. cocalc**

```sh
COCALC_CUBICLE=volume.raw OMP_NUM_THREADS=8 ./cocalc volume.raw Z Y X 4 > pairs.txt
```

- `COCALC_CUBICLE` is the same path you passed to Cubicle's `-f`.
- In this mode the raw file and `h` are not read, since the slabs come from
  Cubicle, but all five arguments must still be given. `Z Y X` must match
  the size Cubicle was given.
- cocalc reads the slab layout from `volume.raw_morse_info.txt`. Dumps made
  by an older version of the patch don't have that file: run Cubicle again.
- Values come from Cubicle, so `COCALC_U16` is not needed. This mode is
  sublevel only, and `-s` has no effect.

**3. Clean up:** delete the `volume.raw_morse_*` files.

## Applying the Cubicle patch

The patch applies to upstream Cubicle commit `d90fdf5` and adds:

- `--dumpmorse`: write each slab's Morse complex, and the slab layout, to files
  and skip Cubicle's own persistence computation. Without this flag, the
  patched Cubicle behaves like upstream.
- a `Cubicle16` build target: identical to `Cubicle`, but reads `uint16` voxels.

From the root of this repository:

```sh
git clone https://bitbucket.org/hubwag/cubicle.git
git -C cubicle checkout d90fdf5
git -C cubicle apply ../cubicle-dumpmorse.patch

cmake -S cubicle -B cubicle/build -DCMAKE_BUILD_TYPE=Release
cmake --build cubicle/build -j 8
```

This builds `cubicle/build/Cubicle` (uint8) and `cubicle/build/Cubicle16`
(uint16). Cubicle's dependencies (STXXL, PHAT, ...) are bundled with it and
built by the same command. With CMake 4 or newer, add
`-DCMAKE_POLICY_VERSION_MINIMUM=3.5` to the first `cmake` command, because
Cubicle's build file asks for an older CMake.

Cubicle is by Hubert Wagner; see *Slice, Simplify and Stitch:
Topology-Preserving Simplification Scheme for Massive Voxel Data* (SoCG 2023).
