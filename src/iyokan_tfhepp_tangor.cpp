// Tangor wrapper for Iyokan's iyokan_tfhepp.cpp that integrates Tangor's
// CKKS-based homomorphic RAM and EvalKey sidecar discovery without modifying
// external Iyokan checkout sources.

#include "iyokan_tfhepp.hpp"
#include "packet.hpp"
#include "iyokan-ckks-ram.hpp"

// Record the EvalKey path whenever Iyokan loads an EvalKey archive so Tangor
// can automatically discover an adjacent "<eval.key>.tutti" refresh key.
template <>
inline TFHEpp::EvalKey readFromArchive<TFHEpp::EvalKey>(
    const std::string& path)
{
    TFHEpp::EvalKey ret;
    readFromArchive<TFHEpp::EvalKey>(ret, path);
    Tangor::setCkksRamEvalKeyPath(path);
    return ret;
}

#define makeTFHEppRAMNetwork Tangor::makeTangorRAMNetwork
#include "iyokan_tfhepp.cpp"
#undef makeTFHEppRAMNetwork
