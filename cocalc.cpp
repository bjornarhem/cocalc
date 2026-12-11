// cocalc: exact persistent homology of large 3D voxel volumes, computed slab by slab.
//
// The volume is a cubical complex in the T-construction: voxels are the 3-cells, and every
// lower-dimensional cell takes the minimum value of the voxels it touches (sublevel filtration).
// It is cut along z into slabs of h voxels. Each slab is reduced on its own: persistence pairs
// that are completed within the slab are output right away, and the remaining columns -- those
// still touching the slab's cut planes -- are written to a temporary file. Neighbouring pieces
// are then merged up a tree, K at a time: each merge makes the shared planes interior, reduces
// them away, outputs the pairs that are now complete, and passes on only the columns that touch
// the outer planes of the merged region. The full boundary matrix is never built.
//
// Instead of reducing each slab's full complex, cocalc can read each slab's Morse complex from
// the files written by a patched Cubicle (`Cubicle -f <volume> --dumpmorse`) and reduce that.
//
// Cells are addressed on the doubled grid: cell (a,b,c), with a in [0,2Z], b in [0,2Y] and
// c in [0,2X], has dimension = number of odd coordinates, and global index a*DY*DX + b*DX + c.
//
// usage: cocalc volume.raw Z Y X h [-s]
//   volume.raw    raw voxels, C order [Z][Y][X] (x fastest); uint8, or uint16 with COCALC_U16=1
//   Z Y X         volume size; the volume is cut into slabs along Z
//   h             slab height in voxels
//   -s            superlevel filtration (values are negated)
// environment:
//   COCALC_U16=1             read uint16 voxels
//   COCALC_CUBICLE=<path>    read the slabs' Morse complexes written by `Cubicle -f <path> --dumpmorse`
//   PIECES_PER_MERGE=K       number of pieces merged at once (default 2)
//   OMP_NUM_THREADS=n        slabs (and merges) processed in parallel
// Persistence pairs (finite, birth < death) go to stdout, one "dim birth death" per line;
// a short summary goes to stderr.
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <string>
#include <unordered_map>
#include <vector>
#include <omp.h>
#include <sys/resource.h>
#include <unistd.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif
using std::vector;

static int g_k = 2;                                    // pieces merged at once (PIECES_PER_MERGE, >= 2)
static double g_slab_rss = 0, g_merge_rss = 0;         // highest resident memory seen per phase (MB)

static inline double now_s() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
// Peak resident memory of the process so far (MB).
static double peak_mb() {
    struct rusage r; getrusage(RUSAGE_SELF, &r);
#ifdef __APPLE__
    return r.ru_maxrss / (1024.0 * 1024.0);           // bytes on macOS
#else
    return r.ru_maxrss / 1024.0;                       // kilobytes on Linux
#endif
}
// Current resident memory (MB), from /proc; 0 where /proc is not available.
static double cur_rss_mb() {
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256]; long kb = 0;
    while (fgets(line, sizeof line, f)) if (sscanf(line, "VmRSS: %ld kB", &kb) == 1) break;
    fclose(f);
    return kb / 1024.0;
}
static void note_rss(double& slot) {                   // thread-safe running maximum of cur_rss_mb()
    double r = cur_rss_mb();
    #pragma omp critical(memstat)
    if (r > slot) slot = r;
}

static int Z, Y, X, DZ, DY, DX;
// Voxels are streamed: each thread holds only the voxel rows of the slab it is working on,
// rows [gvox_base, gvox_base + nrows). Reads use pread, so threads don't share a file position.
static thread_local vector<int> gvox;
static thread_local long gvox_base = 0;
static int   g_fd = -1;                                // voxel file
static bool  g_super = false;                          // -s
static bool  g_u16 = false;                            // COCALC_U16
static int   g_voff = 0;                               // added back to output values (see load_slab)
static inline int Vx(int z, int y, int x) { return gvox[(long)(z - gvox_base) * Y * X + y * X + x]; }

// Load the voxel rows that slab [z0,z1) needs: [z0-1, z1], clamped to [0,Z) -- cells on the
// slab's planes also touch the voxels just outside it.
static void load_slab(int z0, int z1) {
    const int lo = std::max(0, z0 - 1), hi = std::min(Z, z1 + 1);
    const long n = (long)(hi - lo) * Y * X;
    gvox_base = lo;
    const int bpv = g_u16 ? 2 : 1;                     // bytes per voxel
    static thread_local vector<uint8_t> u8;
    static thread_local vector<uint16_t> u16;
    char* buf;
    if (g_u16) { u16.resize(n); buf = (char*)u16.data(); } else { u8.resize(n); buf = (char*)u8.data(); }
    const long nb = n * bpv;
    const off_t base = (off_t)lo * Y * X * bpv;
    long got = 0;
    while (got < nb) {                                 // pread may return short; loop to fill
        ssize_t r = pread(g_fd, buf + got, (size_t)(nb - got), base + got);
        if (r <= 0) { fprintf(stderr, "cocalc: short read from the volume file\n"); exit(1); }
        got += r;
    }
    gvox.resize(n);
    if (g_u16)   // shifted into int16 range (cell values are stored as int16): order-preserving, so
                 // the pairs are unchanged -- flush_bars adds g_voff back to the printed values
        for (long i = 0; i < n; ++i) gvox[i] = g_super ? 32767 - (int)u16[i] : (int)u16[i] - 32768;
    else
        for (long i = 0; i < n; ++i) gvox[i] = g_super ? -(int)u8[i] : (int)u8[i];
}

// Value of the cell at doubled coordinates (a,b,c): the minimum over the voxels it touches.
static int cell_val(int a, int b, int c) {
    int z0, z1, y0, y1, x0, x1;
    if (a & 1) z0 = z1 = (a-1)/2; else { z0 = a/2 - 1; z1 = a/2; }
    if (b & 1) y0 = y1 = (b-1)/2; else { y0 = b/2 - 1; y1 = b/2; }
    if (c & 1) x0 = x1 = (c-1)/2; else { x0 = c/2 - 1; x1 = c/2; }
    int m = INT_MAX;
    for (int z = z0; z <= z1; ++z) { if (z < 0 || z >= Z) continue;
    for (int y = y0; y <= y1; ++y) { if (y < 0 || y >= Y) continue;
    for (int x = x0; x <= x1; ++x) { if (x < 0 || x >= X) continue;
        int v = Vx(z, y, x); if (v < m) m = v; } } }
    return m;
}

struct Pair { int dim, birth, death; };

// Finished pairs are written to stdout as they are found instead of being collected, so memory
// does not grow with the number of pairs. Called by one thread at a time (inside a critical).
static long g_npairs = 0;
static inline void flush_bars(vector<Pair>& lb) {
    for (const Pair& p : lb) printf("%d %d %d\n", p.dim, p.birth + g_voff, p.death + g_voff);
    g_npairs += (long)lb.size();
    vector<Pair>().swap(lb);                           // release this thread's buffer now
}

// One boundary-matrix column, in global cell indices (so columns from different pieces line up).
struct Col { long g; int val; int dim; vector<long> bd; };

// Temporary-file record: g, val, dim, nbd, bd[nbd].
static void write_col(FILE* f, const Col& c) {
    int v = c.val, d = c.dim, n = (int)c.bd.size();
    fwrite(&c.g, sizeof(long), 1, f);
    fwrite(&v, sizeof(int), 1, f);
    fwrite(&d, sizeof(int), 1, f);
    fwrite(&n, sizeof(int), 1, f);
    if (n) fwrite(c.bd.data(), sizeof(long), (size_t)n, f);
}
static bool read_col(FILE* f, Col& c) {
    if (fread(&c.g, sizeof(long), 1, f) != 1) return false;   // EOF
    int v, d, n;
    if (fread(&v, sizeof(int), 1, f) != 1 ||
        fread(&d, sizeof(int), 1, f) != 1 ||
        fread(&n, sizeof(int), 1, f) != 1) return false;
    c.val = v; c.dim = d; c.bd.resize(n);
    if (n && fread(c.bd.data(), sizeof(long), (size_t)n, f) != (size_t)n) return false;
    return true;
}

// a = a XOR b over F2 (symmetric difference of two sorted, duplicate-free index sets);
// tmp is reusable scratch.
static inline void xor_cols(vector<int>& a, const vector<int>& b, vector<int>& tmp) {
    tmp.clear();
    std::set_symmetric_difference(a.begin(), a.end(), b.begin(), b.end(),
                                  std::back_inserter(tmp));
    a.swap(tmp);
}

// The reduction used for slabs and for merges. Cells are given in filtration order
// (posInt/posVal/posDim, M of them); each INTERNAL cell's boundary is already split into its
// internal part colInt (entries that are internal cells) and its border part colBdy (entries on
// the region's outer planes), as sorted local positions. Left-to-right reduce colInt, applying
// the same column operations to colBdy; then, per column, delete the border entries above the
// internal pivot and either (a) output a pair that is complete within the region into `bars` and
// mark both cells `dropped`, or (b) keep the column as {pivot} ∪ {border entries} for later merges.
static void reduce_region(long M, const vector<uint8_t>& posInt,
                          const vector<int>& posVal, const vector<uint8_t>& posDim,
                          vector<vector<int>>& colInt, vector<vector<int>>& colBdy,
                          vector<uint8_t>& dropped, vector<Pair>& bars) {
    vector<int> low_inv(M, -1), tmp;
    for (int d=3; d>=1; --d) {
        for (long q = 0; q < M; ++q) {
            if (!posInt[q] || posDim[q] != d) continue;                     // only internal columns
            while (!colInt[q].empty()) {
                long p = colInt[q].back();
                long r = low_inv[p];
                if (r == -1) break;
                xor_cols(colInt[q], colInt[r], tmp);
                xor_cols(colBdy[q], colBdy[r], tmp);
            }
            if (!colInt[q].empty()) {
                long p = colInt[q].back();
                low_inv[p] = q;
                // clearing: the pivot's own column will never be needed
                if (colBdy[q].empty() || p > colBdy[q].back()) {
                    colInt[p].clear();
                    colBdy[p].clear();
                }
            }
        }
    }

    // Delete colBdy entries above the internal pivot, then output the pairs that are complete.
    for (long q = 0; q < M; ++q) {
        if (!posInt[q] || colInt[q].empty()) continue;
        int p = colInt[q].back();
        auto it = std::lower_bound(colBdy[q].begin(), colBdy[q].end(), p);
        colBdy[q].erase(colBdy[q].begin(), it);       // delete entries above the pivot
        if (colBdy[q].empty()) {                       // pair (p,q) is complete
            dropped[q] = dropped[p] = 1;
            if (posVal[q] > posVal[p]) bars.push_back({posDim[p], posVal[p], posVal[q]});
        } else {
            colBdy[q].insert(colBdy[q].begin(), p);    // remaining column = {pivot} ∪ border
        }
    }
}

// A region of the volume: the voxel box [z0,z1) x [y0,y1) x [x0,x1). Each face is an outer
// plane of the region unless it lies on the volume's boundary (e.g. z0==0 or z1==Z). Slabs and
// merged pieces span the full cross-section, so only their z-faces can be outer planes.
struct Box { int z0, z1, y0, y1, x0, x1; };
static inline bool is_border(long g, Box bx) {
    int a  = (int)(g / ((long)DY * DX));              // doubled coords of cell g
    long t = g % ((long)DY * DX);
    int b  = (int)(t / DX), c = (int)(t % DX);
    return (a == 2*bx.z0 && bx.z0 > 0) || (a == 2*bx.z1 && bx.z1 < Z)
        || (b == 2*bx.y0 && bx.y0 > 0) || (b == 2*bx.y1 && bx.y1 < Y)
        || (c == 2*bx.x0 && bx.x0 > 0) || (c == 2*bx.x1 && bx.x1 < X);
}
// Flat open-addressing hash map, long key -> int value, with linear probing in contiguous
// arrays (about one cache miss per lookup). Keys are >= 0.
struct FlatMap {
    vector<long> keys; vector<int> vals; long mask;
    explicit FlatMap(long n) {
        long cap = 16; while (cap < n * 2) cap <<= 1;   // <= 50% load factor
        keys.assign(cap, -1); vals.assign(cap, 0); mask = cap - 1;
    }
    static inline long hash(long k) { return (k * 0x9E3779B97F4A7C15L) >> 28; }
    inline void put(long k, int v) {
        long h = hash(k) & mask;
        while (keys[h] != -1) h = (h + 1) & mask;
        keys[h] = k; vals[h] = v;
    }
    inline int get(long k) const {
        long h = hash(k) & mask;
        while (keys[h] != -1) { if (keys[h] == k) return vals[h]; h = (h + 1) & mask; }
        return -1;
    }
};

// A node of the merge tree: its region, its remaining columns (in a temporary file) and their count.
struct Piece { Box box; FILE* f; long ncols; };

// Reduce one slab from its voxels: output the pairs completed within the slab and return its
// remaining columns (in global indices) as a Piece.
static Piece reduce_slab(Box box, vector<Pair>& bars) {
    const int aLo = 2*box.z0, aHi = 2*box.z1;         // the slab's cells, in doubled coords
    const int bLo = 2*box.y0, bHi = 2*box.y1;
    const int cLo = 2*box.x0, cHi = 2*box.x1;
    const int na = aHi-aLo+1, nb = bHi-bLo+1, nc = cHi-cLo+1;
    const long M = (long)na * nb * nc;                // number of cells in the slab
    if (M > (long)INT_MAX) {                          // positions are stored as int32
        fprintf(stderr, "cocalc: slab too large (%ld cells); use a smaller h\n", M);
        exit(2);
    }
    auto lin = [&](int a, int b, int c) {             // doubled coords -> local index
        return (long)(a-aLo)*nb*nc + (long)(b-bLo)*nc + (c-cLo);
    };
    auto decode = [&](long L, int& a, int& b, int& c) {   // local index -> doubled coords
        a = (int)(L / ((long)nb*nc)) + aLo;
        long t = L % ((long)nb*nc);
        b = (int)(t / nc) + bLo; c = (int)(t % nc) + cLo;
    };
    auto glob = [&](long L) -> long {                 // local index -> global index
        int a, b, c; decode(L, a, b, c);
        return (long)a*DY*DX + (long)b*DX + c;
    };

    // Per cell: value (int16; see load_slab for uint16 input), dimension, and whether it is
    // internal (not on one of the slab's cut planes).
    vector<int16_t> val(M);
    vector<uint8_t> dim(M), isInt(M);
    for (int a = aLo; a <= aHi; ++a) {
        bool ab = (a==aLo && box.z0>0) || (a==aHi && box.z1<Z);
        for (int b = bLo; b <= bHi; ++b) {
            bool bb = (b==bLo && box.y0>0) || (b==bHi && box.y1<Y);
            for (int c = cLo; c <= cHi; ++c) {
                bool cb = (c==cLo && box.x0>0) || (c==cHi && box.x1<X);
                long L = lin(a, b, c);
                dim[L]   = (a & 1) + (b & 1) + (c & 1);
                val[L]   = cell_val(a, b, c);
                isInt[L] = !(ab || bb || cb);
            }
        }
    }

    // Filtration order (value, then dimension, then local index), by counting sort.
    vector<int> order(M);
    int vmin = INT_MAX, vmax = INT_MIN;
    for (long L = 0; L < M; ++L) { if (val[L] < vmin) vmin = val[L]; if (val[L] > vmax) vmax = val[L]; }
    const int NB = 4 * (vmax - vmin + 1);
    auto bucket = [&](long L) { return (val[L] - vmin) * 4 + dim[L]; };
    vector<long> cnt(NB + 1, 0);
    for (long L = 0; L < M; ++L) ++cnt[bucket(L) + 1];
    for (int bk = 0; bk < NB; ++bk) cnt[bk + 1] += cnt[bk];
    for (long L = 0; L < M; ++L) order[cnt[bucket(L)]++] = (int)L;
    vector<int> pos(M);
    for (long i = 0; i < M; ++i) pos[order[i]] = (int)i;

    // Boundary matrix of the slab, split into internal and border parts.
    vector<vector<int>> colInt(M), colBdy(M);
    vector<uint8_t> posInt(M), posDim(M); vector<int> posVal(M);
    for (long i = 0; i < M; ++i) { long L = order[i]; posInt[i] = isInt[L]; posDim[i] = (uint8_t)dim[L]; posVal[i] = val[L]; }
    for (long i = 0; i < M; ++i) {
        long L = order[i];
        if (!isInt[L]) continue;                      // only internal columns are reduced
        int a, b, c; decode(L, a, b, c);
        int nbr[6]; int k = 0;                         // boundary faces (as positions)
        if (a & 1) { nbr[k++] = pos[lin(a-1,b,c)]; nbr[k++] = pos[lin(a+1,b,c)]; }
        if (b & 1) { nbr[k++] = pos[lin(a,b-1,c)]; nbr[k++] = pos[lin(a,b+1,c)]; }
        if (c & 1) { nbr[k++] = pos[lin(a,b,c-1)]; nbr[k++] = pos[lin(a,b,c+1)]; }
        for (int x = 1; x < k; ++x) {                  // insertion sort (k <= 6)
            int v = nbr[x], y = x - 1;
            while (y >= 0 && nbr[y] > v) { nbr[y+1] = nbr[y]; --y; }
            nbr[y+1] = v;
        }
        int ib[6], bb[6]; int ni = 0, nbd = 0;         // partition, preserving sorted order
        for (int x = 0; x < k; ++x) { if (posInt[nbr[x]]) ib[ni++] = nbr[x]; else bb[nbd++] = nbr[x]; }
        colInt[i].assign(ib, ib + ni);
        colBdy[i].assign(bb, bb + nbd);
    }
    vector<uint8_t> dropped(M, 0);
    reduce_region(M, posInt, posVal, posDim, colInt, colBdy, dropped, bars);

    // Write one remaining column per cell this slab owns, in global indices. A slab owns the
    // half-open range [2*z0, 2*z1), plus its top plane only at the top of the volume, so every
    // cell is written by exactly one slab. Internal cells write their reduced border part;
    // cells on a cut plane write their boundary within the plane.
    FILE* out = tmpfile();
    if (!out) { perror("cocalc: tmpfile"); exit(1); }
    long nout = 0;
    for (long i = 0; i < M; ++i) {
        if (dropped[i]) continue;
        const long L = order[i];
        int a, b, c; decode(L, a, b, c);
        bool owned = ((a < aHi) || (a == aHi && box.z1 == Z))
                  && ((b < bHi) || (b == bHi && box.y1 == Y))
                  && ((c < cHi) || (c == cHi && box.x1 == X));
        if (!owned) continue;
        Col cc; cc.g = glob(L); cc.val = posVal[i]; cc.dim = posDim[i];
        if (posInt[i]) {
            for (int e : colBdy[i]) cc.bd.push_back(glob(order[e]));
        } else {                                       // boundary within the cut plane
            if (a & 1) { cc.bd.push_back((long)(a-1)*DY*DX + (long)b*DX + c);
                         cc.bd.push_back((long)(a+1)*DY*DX + (long)b*DX + c); }
            if (b & 1) { cc.bd.push_back((long)a*DY*DX + (long)(b-1)*DX + c);
                         cc.bd.push_back((long)a*DY*DX + (long)(b+1)*DX + c); }
            if (c & 1) { cc.bd.push_back((long)a*DY*DX + (long)b*DX + (c-1));
                         cc.bd.push_back((long)a*DY*DX + (long)b*DX + (c+1)); }
        }
        std::sort(cc.bd.begin(), cc.bd.end());
        write_col(out, cc); ++nout;
    }
    note_rss(g_slab_rss);
    return Piece{box, out, nout};
}

// Read one slab's Morse complex from the files written by `Cubicle --dumpmorse`, reduce it, and
// return its remaining columns as a Piece:
//   <prefix>_morse_<chunk>.cells : records (int32 dim, int64 value, int64 cell id, int64 a)
//   <prefix>_morse_<chunk>.rels  : records (int64 critical cell id, int64 boundary cell id)
// Cubicle uses the same doubled grid (plus padding), so its cell ids map directly to global
// indices. A critical cell on a cut plane is listed by only one of the two slabs that share it,
// so a boundary entry may name a cell listed by the neighbouring slab; such cells are added here
// as reference-only border cells, and the merge matches them up by global index.
static Piece read_cubicle_slab(const std::string& prefix, int chunk, Box box,
                               long lyx, long lx, vector<Pair>& bars) {
    auto idg = [&](long id)->long {                  // Cubicle cell id -> global index
        long a = id / lyx - 6;                        // Cubicle's padding: 6 in doubled z,
        long rem = id % lyx; long b = rem / lx - 2, c = rem % lx - 2;   // 2 in doubled y and x
        return a*(long)DY*DX + (long)b*DX + c;
    };
    const std::string base = prefix + "_morse_" + std::to_string(chunk);
    FILE* cf = fopen((base+".cells").c_str(), "rb");
    FILE* rf = fopen((base+".rels").c_str(), "rb");
    if (!cf || !rf) { fprintf(stderr, "cocalc: cannot open %s.{cells,rels}\n", base.c_str()); exit(1); }
    // critical cells
    vector<long> rid, rg; vector<int> rval; vector<uint8_t> rdim;
    { int32_t d; int64_t v,i,a;
      while (fread(&d,4,1,cf)==1) { if(fread(&v,8,1,cf)!=1||fread(&i,8,1,cf)!=1||fread(&a,8,1,cf)!=1) break;
          rid.push_back(i); rg.push_back(idg(i)); rval.push_back((int)v); rdim.push_back((uint8_t)d); } }
    fclose(cf);
    const long nReal = (long)rid.size();
    vector<int> ord(nReal); for (long i=0;i<nReal;++i) ord[i]=(int)i;
    std::sort(ord.begin(), ord.end(), [&](int A,int B){
        if(rval[A]!=rval[B]) return rval[A]<rval[B];
        if(rdim[A]!=rdim[B]) return rdim[A]<rdim[B];
        return rg[A]<rg[B]; });
    std::unordered_map<long,int> cpos; cpos.reserve(nReal*3);
    for (long k=0;k<nReal;++k) cpos[rid[ord[k]]] = (int)k;
    // boundary relations, grouped by critical cell; cells listed by the neighbouring slab
    // become reference-only entries
    std::unordered_map<long,vector<long>> bd;          // critical cell id -> boundary cell ids
    vector<long> plg;                                  // global index of each reference-only cell
    { int64_t cof, fac;
      while (fread(&cof,8,1,rf)==1) { if(fread(&fac,8,1,rf)!=1) break;
          bd[cof].push_back(fac);
          if (cpos.find(fac)==cpos.end()) { cpos[fac] = (int)(nReal + plg.size()); plg.push_back(idg(fac)); } } }
    fclose(rf);
    const long nPl = (long)plg.size(), Mc = nReal + nPl;
    vector<uint8_t> posInt(Mc), posDim(Mc,0); vector<int> posVal(Mc,0); vector<long> cLg(Mc);
    for (long k=0;k<nReal;++k){ long L=ord[k]; posInt[k]=(uint8_t)!is_border(rg[L],box); posVal[k]=rval[L];
        posDim[k]=rdim[L]; cLg[k]=rg[L]; }
    for (long k=0;k<nPl;++k){ posInt[nReal+k]=0; cLg[nReal+k]=plg[k]; }   // border, reference only
    vector<vector<int>> colInt(Mc), colBdy(Mc);
    for (long k=0;k<nReal;++k){ auto it=bd.find(rid[ord[k]]); if(it==bd.end()) continue;
        for (long fac: it->second){ int p=cpos[fac]; (posInt[p]?colInt[k]:colBdy[k]).push_back(p); }
        std::sort(colInt[k].begin(),colInt[k].end()); std::sort(colBdy[k].begin(),colBdy[k].end()); }
    vector<uint8_t> dropped(Mc,0);
    reduce_region(Mc, posInt, posVal, posDim, colInt, colBdy, dropped, bars);
    FILE* out = tmpfile(); if(!out){ perror("cocalc: tmpfile"); exit(1); }
    long nout = 0;
    for (long k=0;k<nReal;++k) if(!dropped[k]) {        // write only cells listed by this slab
        Col cc; cc.g=cLg[k]; cc.val=posVal[k]; cc.dim=posDim[k];
        for (int e: colBdy[k]) cc.bd.push_back(cLg[e]);
        std::sort(cc.bd.begin(), cc.bd.end()); write_col(out, cc); ++nout;
    }
    note_rss(g_slab_rss);
    return Piece{box, out, nout};
}

// Merge K >= 2 consecutive pieces (group[0] lowest; group[k].box.z1 == group[k+1].box.z0).
// Every plane shared by two of the pieces becomes interior to the merged region and is reduced
// away; finished pairs go to `bars`, and the columns still touching the merged region's outer
// planes are written to a new Piece. Columns are matched up by global index, so all K-1 shared
// planes are handled in one pass. The reduction is the same as for a slab; only the input
// columns differ (read from the pieces' files instead of built from voxels).
static Piece merge(vector<Piece>& group, vector<Pair>& bars) {
    // Merged region: the union of the pieces' boxes.
    Box box = group[0].box;
    long total = 0;
    for (const Piece& P : group) {
        box.z0 = std::min(box.z0, P.box.z0); box.z1 = std::max(box.z1, P.box.z1);
        box.y0 = std::min(box.y0, P.box.y0); box.y1 = std::max(box.y1, P.box.y1);
        box.x0 = std::min(box.x0, P.box.x0); box.x1 = std::max(box.x1, P.box.x1);
        total += P.ncols;
    }

    vector<Col> cols; cols.reserve(total);
    Col c;
    for (Piece& P : group) {
        rewind(P.f); while (read_col(P.f, c)) cols.push_back(std::move(c));
        fclose(P.f);
    }

    std::sort(cols.begin(), cols.end(), [](const Col& a, const Col& b) {
        if (a.val != b.val) return a.val < b.val;     // filtration order: value, dim, index
        if (a.dim != b.dim) return a.dim < b.dim;
        return a.g < b.g;
    });
    const long M = (long)cols.size();
    if (M > (long)INT_MAX) {
        fprintf(stderr, "cocalc: merge too large (%ld columns)\n", M); exit(2);
    }
    FlatMap gpos(M);                                   // global index -> sorted position
    for (long i = 0; i < M; ++i) gpos.put(cols[i].g, (int)i);
    auto posof = [&](long g) -> int { return gpos.get(g); };

    // A column may reference a cell on the merged region's top plane (a == 2*z1), which belongs
    // to the piece above and is absent here. Each such cell gets a virtual position >= M: it is
    // never a pivot and sorts after every interior pivot, so it is carried along untouched until
    // the piece above is merged in.
    std::unordered_map<long, int> ext_fwd;
    vector<long> ext_rev;
    auto vpos = [&](long g) -> int {
        auto it = ext_fwd.find(g);
        if (it != ext_fwd.end()) return it->second;
        int fp = (int)(M + (long)ext_rev.size());
        ext_fwd.emplace(g, fp); ext_rev.push_back(g); return fp;
    };

    // Classify each cell (interior, or on the merged region's outer planes) and split each
    // interior column's boundary into colInt / colBdy. Border columns pass through unchanged.
    vector<uint8_t> posInt(M), posDim(M);
    vector<int>     posVal(M);
    vector<vector<int>> colInt(M), colBdy(M);
    for (long i = 0; i < M; ++i) {                      // classify every cell first, so that
        posInt[i] = !is_border(cols[i].g, box);         // posInt[p] is valid for any entry p
        posVal[i] = cols[i].val; posDim[i] = (uint8_t)cols[i].dim;
    }
    for (long i = 0; i < M; ++i) {
        if (!posInt[i]) continue;                      // border column: keep as is
        for (long g : cols[i].bd) {
            int p = posof(g);
            if (p >= 0) (posInt[p] ? colInt[i] : colBdy[i]).push_back(p);
            else if (is_border(g, box)) colBdy[i].push_back(vpos(g));   // on the top plane
            else fprintf(stderr, "cocalc: internal error: missing boundary cell %ld\n", g);
        }
        vector<long>().swap(cols[i].bd);               // free the global-index copy
    }
    for (long i = 0; i < M; ++i) {
        if (!posInt[i]) continue;
        std::sort(colInt[i].begin(), colInt[i].end());
        std::sort(colBdy[i].begin(), colBdy[i].end());
    }
    FlatMap(0).keys.swap(gpos.keys); FlatMap(0).vals.swap(gpos.vals);   // free the map

    vector<uint8_t> dropped(M, 0);
    reduce_region(M, posInt, posVal, posDim, colInt, colBdy, dropped, bars);
    note_rss(g_merge_rss);

    FILE* out = tmpfile();
    if (!out) { perror("cocalc: tmpfile"); exit(1); }
    long nout = 0;
    for (long i = 0; i < M; ++i) {
        if (dropped[i]) continue;
        Col cc; cc.g = cols[i].g; cc.val = cols[i].val; cc.dim = cols[i].dim;
        if (posInt[i])                                 // positions -> global indices
            for (int e : colBdy[i]) cc.bd.push_back((long)e < M ? cols[e].g : ext_rev[e - (int)M]);
        else cc.bd = std::move(cols[i].bd);            // border column: unchanged
        std::sort(cc.bd.begin(), cc.bd.end());
        write_col(out, cc);
        ++nout;
    }
    return Piece{box, out, nout};
}

int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s volume.raw Z Y X h [-s]\n", argv[0]); return 1; }
    const double t_start = now_s();
    const char* path = argv[1];
    Z = atoi(argv[2]); Y = atoi(argv[3]); X = atoi(argv[4]);
    const int h = atoi(argv[5]);
    const bool super = (argc > 6 && std::string(argv[6]) == "-s");
    if (Z <= 0 || Y <= 0 || X <= 0 || h <= 0) { fprintf(stderr, "cocalc: Z, Y, X and h must be positive\n"); return 1; }
    DZ = 2*Z + 1; DY = 2*Y + 1; DX = 2*X + 1;
    if (const char* e = getenv("PIECES_PER_MERGE")) { g_k = atoi(e); if (g_k < 2) g_k = 2; }
#ifdef __GLIBC__
    // Allocate large blocks (the per-slab arrays) with mmap, so they are returned to the OS when
    // freed. Otherwise glibc's threshold grows over time and later large blocks stay on the heap,
    // which raises peak memory.
    mallopt(M_MMAP_THRESHOLD, 128 * 1024);
#endif

    const char* cubicle = getenv("COCALC_CUBICLE");
    vector<Piece> pieces;

    // Phase 1: reduce every slab, in parallel -- from its voxels, or from Cubicle's Morse complex.
    double t_slabs = now_s();
    if (cubicle) {
        const std::string pre = cubicle;
        // Slab layout, written by Cubicle after the last slab: "Z Y X slab_height num_slabs".
        // Slab c is slices [c*ch, min(Z, (c+1)*ch)). It cannot be read off the cells: a slab
        // need not list any cell on its top plane, or any cell at all.
        const std::string info = pre + "_morse_info.txt";
        int iz = 0, iy = 0, ix = 0, ch = 0, nc = 0;
        { FILE* t = fopen(info.c_str(), "r");
          if (!t) { fprintf(stderr, "cocalc: no %s (run the patched Cubicle with --dumpmorse "
                            "first, and let it finish)\n", info.c_str()); return 1; }
          const int got = fscanf(t, "%d %d %d %d %d", &iz, &iy, &ix, &ch, &nc);
          fclose(t);
          if (got != 5 || ch <= 0 || nc <= 0 || (long)(nc-1)*ch >= iz || (long)nc*ch < iz) {
              fprintf(stderr, "cocalc: cannot read the slab layout in %s\n", info.c_str()); return 1; } }
        if (iz != Z || iy != Y || ix != X) {
            fprintf(stderr, "cocalc: %s is for Z Y X = %d %d %d, not %d %d %d\n",
                    info.c_str(), iz, iy, ix, Z, Y, X); return 1; }
        for (int c = 0; c < nc; ++c)                       // check every slab's files up front
            for (const char* ext : {".cells", ".rels"}) {
                const std::string fn = pre + "_morse_" + std::to_string(c) + ext;
                FILE* t = fopen(fn.c_str(), "rb");
                if (!t) { fprintf(stderr, "cocalc: cannot open %s\n", fn.c_str()); return 1; }
                fclose(t);
            }
        const long lyx = (long)(2*Y+5)*(2*X+5), lx = (2*X+5);   // Cubicle's padded doubled grid
        pieces.resize(nc);
        #pragma omp parallel
        { vector<Pair> lbars;
          #pragma omp for schedule(dynamic,1)
          for (int c = 0; c < nc; ++c) {
              Box bx{ c*ch, std::min(Z, (c+1)*ch), 0, Y, 0, X };
              pieces[c] = read_cubicle_slab(pre, c, bx, lyx, lx, lbars);
          }
          #pragma omp critical(pairs)
          flush_bars(lbars);
        }
    } else {
        FILE* img = fopen(path, "rb");
        if (!img) { perror(path); return 1; }
        g_fd = fileno(img);
        g_super = super;
        g_u16 = getenv("COCALC_U16") != nullptr;
        if (g_u16) g_voff = super ? -32767 : 32768;        // undo load_slab's shift (-s: prints -v)
        for (int z0 = 0; z0 < Z; z0 += h)
            pieces.push_back(Piece{{z0, std::min(Z, z0 + h), 0, Y, 0, X}, nullptr, 0});
        #pragma omp parallel
        {
          vector<Pair> lbars;
          #pragma omp for schedule(dynamic,1)
          for (long i = 0; i < (long)pieces.size(); ++i) {
              load_slab(pieces[i].box.z0, pieces[i].box.z1);
              pieces[i] = reduce_slab(pieces[i].box, lbars);
          }
          #pragma omp critical(pairs)
          flush_bars(lbars);
        }
        fclose(img);
    }
    t_slabs = now_s() - t_slabs;
    const long nslabs = (long)pieces.size();
#ifdef __GLIBC__
    malloc_trim(0);
#endif

    // Phase 2: merge neighbouring pieces up a tree, K at a time. The merges within one level are
    // independent and run in parallel; a leftover piece at the end of a level is carried up as is.
    double t_merge = now_s();
    long nmerges = 0;
    const long K = g_k;
    while (pieces.size() > 1) {
        const long np = (long)pieces.size(), ng = (np + K - 1) / K;
        vector<Piece> next(ng);
        #pragma omp parallel
        {
          vector<Pair> lbars;
          #pragma omp for schedule(dynamic,1)
          for (long j = 0; j < ng; ++j) {
              const long i0 = j * K, i1 = std::min(i0 + K, np);
              if (i1 - i0 >= 2) {
                  vector<Piece> grp(pieces.begin() + i0, pieces.begin() + i1);
                  next[j] = merge(grp, lbars);
                  #pragma omp atomic
                  ++nmerges;
              } else next[j] = pieces[i0];
          }
          #pragma omp critical(pairs)
          flush_bars(lbars);
        }
        pieces.swap(next);
    }
    t_merge = now_s() - t_merge;
    if (!pieces.empty() && pieces[0].f) fclose(pieces[0].f);   // whole volume: no columns remain

    fprintf(stderr, "cocalc: %ld slabs, %ld merges, %ld pairs\n", nslabs, nmerges, g_npairs);
    fprintf(stderr, "cocalc: time %.2f s (slabs %.2f s, merging %.2f s, %d threads), "
            "peak memory %.0f MB (slabs %.0f MB, merging %.0f MB)\n",
            now_s() - t_start, t_slabs, t_merge, omp_get_max_threads(),
            peak_mb(), g_slab_rss, g_merge_rss);
    return 0;
}
