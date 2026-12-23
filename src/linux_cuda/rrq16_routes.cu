#include "rrq16_cuda.hpp"
#include "../patchgeom16/linux_cuda/patchgeom16_routes.cuh"

namespace rrq16::detail {
template<class T> void prepare_routes(DeviceBatch<T>& b, bool gather)
{
    pg16::validate_routes(b);
    if (!gather) return;
    if (!b.mid_ids.empty()) b.mid_index = pg16::make_gather(b.targets,b.mid_ids);
    if (!b.close_ids.empty()) b.close_index = pg16::make_gather(b.targets,b.close_ids);
}

template void prepare_routes(DeviceBatch<double>&, bool);
template void prepare_routes(DeviceBatch<float>&, bool);
}
