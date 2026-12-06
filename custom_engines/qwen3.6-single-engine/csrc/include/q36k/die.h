#pragma once
// Dies (locality domains) of a dual-die GPU (GR100 / VR200: 2 dies, each with half of the HBM).
//
// cudaMalloc memory interleaves both dies in 4 KiB chunks, so about half of every read stream crosses the
// die-to-die link; on VR200 with HBM at 4752 MHz that link caps reads at ~13 TB/s, while reads of die-local
// memory by the same die's SMs reach ~18 TB/s (runs/die-local3). Die-aware kernels therefore take data placed
// in die-local memory (q36-cuda LocalizedBuffer: cuMemCreate with CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN)
// and let each CTA process only the work whose data sits on its own SM's die. The SM -> die map is not a fixed
// function of %smid across boards, so it is probed once at startup (die_probe_kernel, csrc/common/die.cu, launched
// by crates/q36k/src/die.rs) into a small device table that kernels index with %smid (csrc/common/die.cuh).

// Entries of an SM -> die table (indexed by %smid, which is < %nsmid <= this on every supported GPU).
#define Q36K_DIE_MAX_SMS 256
