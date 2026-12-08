#include <cstdio>

#include "engine.h"
#include "generator.h"
#include "model.h"

#define SZ(T) std::printf("%s %zu %zu\n", #T, sizeof(starlight::flash_next::T), alignof(starlight::flash_next::T))

int main() {
    SZ(Config);
    SZ(DeviceBuffer);
    SZ(QMat);
    SZ(BMat);
    SZ(Fp8Mat);
    SZ(HcWeights);
    SZ(LayerWeights);
    SZ(GlobalWeights);
    SZ(WeightOverlay);
    SZ(TpShard);
    SZ(MtpWeights);
    SZ(EngineOptions);
    SZ(K15bLayer);
    SZ(LayerTrace);
    SZ(FetchStats);
    SZ(CacheStats);
    SZ(ChunkStats);
    SZ(Engine);
    SZ(Generator);
    return 0;
}
