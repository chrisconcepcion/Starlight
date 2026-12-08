#pragma once

#include "runtime/contract/sampling.h"
#include "runtime/contract/types.h"
#include "starlight/engine.h"

#include <utility>

namespace starlight::runtime {

[[nodiscard]] inline ResolvedRequestOptions resolve_request_options(const ModelSamplingDefaults& defaults, SamplingMode mode, RequestOptions options) {
    ResolvedRequestOptions resolved;
    resolved.execution.sampling                = resolve_sampling(defaults, mode, options.execution.sampling);
    resolved.execution.requested_output_tokens = options.execution.requested_output_tokens;
    resolved.execution.allow_prefix_reuse      = options.execution.allow_prefix_reuse;
    resolved.stop                              = std::move(options.stop);
    resolved.output                            = options.output;
    resolved.progress                          = std::move(options.progress);
    return resolved;
}

}
