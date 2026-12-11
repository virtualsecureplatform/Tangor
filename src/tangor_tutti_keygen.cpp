#include "tangor_ckks_ram.hpp"

#include <cereal/archives/portable_binary.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

void printUsage(const char* argv0)
{
    std::cerr << "Usage: " << argv0 << " -i <secret.key> -o <eval.key.tutti>\n"
              << "Generates a TUTTI CKKS Boolean refresh key bound to a TFHEpp "
                 "SecretKey.\n";
}

}  // namespace

int main(int argc, char** argv)
{
    std::string inPath;
    std::string outPath;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if ((arg == "-i" || arg == "--in") && i + 1 < argc) {
            inPath = argv[++i];
        }
        else if ((arg == "-o" || arg == "--out") && i + 1 < argc) {
            outPath = argv[++i];
        }
        else if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        }
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            printUsage(argv[0]);
            return 2;
        }
    }
    if (inPath.empty() || outPath.empty()) {
        printUsage(argv[0]);
        return 2;
    }

    try {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();

        TFHEpp::SecretKey sk;
        {
            std::ifstream ifs(inPath, std::ios::binary);
            if (!ifs) {
                std::cerr << "Could not open secret key: " << inPath << "\n";
                return 1;
            }
            cereal::PortableBinaryInputArchive ar(ifs);
            ar(sk);
        }

        const auto tKeygenStart = Clock::now();
        auto key = Tangor::generateTuttiRefreshKey(sk, /*prepareCpu=*/false);
        const auto tSaveStart = Clock::now();
        Tangor::saveTuttiRefreshKey(outPath, key);
        const auto tEnd = Clock::now();

        const double keygenSec =
            std::chrono::duration<double>(tSaveStart - tKeygenStart).count();
        const double saveSec =
            std::chrono::duration<double>(tEnd - tSaveStart).count();
        const double totalSec =
            std::chrono::duration<double>(tEnd - t0).count();
        const double sizeMiB =
            static_cast<double>(std::filesystem::file_size(outPath)) /
            (1024.0 * 1024.0);

        std::cout << std::fixed << std::setprecision(2)
                  << "Generated TUTTI CKKS Boolean refresh key: " << outPath
                  << " (" << sizeMiB << " MiB, keygen " << keygenSec
                  << " s, save " << saveSec << " s, total " << totalSec
                  << " s)\n";
        return 0;
    }
    catch (const std::exception& ex) {
        std::cerr << "tangor-tutti-keygen failed: " << ex.what() << "\n";
        return 1;
    }
}
