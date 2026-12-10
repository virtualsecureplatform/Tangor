#include <wrappedcodelets.hpp>
#include <starpu_build_graph.hpp>
#include <starpu_bound.h>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdio.h>

using namespace Tangor;

int main (int argc, char* argv[]){


    // To see performance
    std::chrono::system_clock::time_point start, init, end;
    start = std::chrono::system_clock::now();

    // reads the cloud key from file
    {
        const std::string path = "./eval.key";
        std::ifstream ifs("./eval.key", std::ios::in | std::ios::binary);
        cereal::PortableBinaryInputArchive ar(ifs);
        ek.serialize(ar);
    }

    // Read input ciphertexts
    {
        std::ifstream ifs("./cloud.data", std::ios::binary);
        cereal::PortableBinaryInputArchive ar(ifs);
        ar(cipherin);
    }

	// Parse JSON netlist
    std::ifstream ifs("./circuit.json", std::ios::in);
    if (ifs.fail()) {
        std::cerr << "failed to read json file" << std::endl;
        return 1;
    }
    const std::string json((std::istreambuf_iterator<char>(ifs)),
                           std::istreambuf_iterator<char>());
    ifs.close();
    const YosysJSONparser::ParsedBC BCnetlist(json);

    if (starpu_init(NULL) != 0) {
        std::cerr << "failed to initialize StarPU" << std::endl;
        return 1;
    }

#ifdef USE_CUFHEPP
    const bool useCufhepp = CufheppInitialize(ek);
    if (useCufhepp)
        std::cout << "Initialized cuFHEpp CUDA backend" << std::endl;
    else
        std::cout << "No StarPU CUDA worker found; using CPU codelets" << std::endl;
#endif

#ifdef USE_HOGE
    std::cout<<"Initializing HOGE"<<std::endl;
    HOGEinit(argv[1],ek);
#endif

    const bool write_starpu_bound_lp =
        std::getenv("TANGOR_WRITE_STARPU_BOUND_LP") != nullptr;
    if (write_starpu_bound_lp)
        starpu_bound_start(1,0);

#ifdef USE_CUFHEPP
    const char* const forcePerGate = std::getenv("TANGOR_FORCE_STARPU_PER_GATE");
    const bool useBatchedGpuCircuit =
        useCufhepp &&
        (forcePerGate == nullptr || forcePerGate[0] != '1' || forcePerGate[1] != '\0');
    if (useBatchedGpuCircuit) {
        std::cout << "Start" << std::endl;
        init = std::chrono::system_clock::now();
        CufheppEvaluateCircuit(BCnetlist, cipherin, cipherout);
        end = std::chrono::system_clock::now();
    } else
#endif
    {
        starpu_build_graph(BCnetlist,ek);
        std::cout<<"Start"<<std::endl;
        init = std::chrono::system_clock::now();

        starpu_task_wait_for_all();
        starpu_sync_outputs_to_host();

        end = std::chrono::system_clock::now();
    }
    if (write_starpu_bound_lp)
        starpu_bound_stop();

    // export the result ciphertexts to a file
    {
        std::ofstream ofs{"./result.data", std::ios::binary};
        cereal::PortableBinaryOutputArchive ar(ofs);
        ar(cipherout);
    }

    if (write_starpu_bound_lp) {
        FILE *f = fopen("minimum_runtime.lp", "w");
        if (f != nullptr) {
            starpu_bound_print_lp(f);
            fclose(f);
        }
    }

#ifdef USE_CUFHEPP
    CufheppCleanUp();
#endif

    starpu_shutdown();

    double time = static_cast<double>(
        std::chrono::duration_cast<std::chrono::microseconds>(init - start)
            .count() /
        1000.0);
    printf("init time %lf[ms]\n", time);

    time = static_cast<double>(
        std::chrono::duration_cast<std::chrono::microseconds>(end - init)
            .count() /
        1000.0);
    printf("run time %lf[ms]\n", time);

    time = static_cast<double>(
        std::chrono::duration_cast<std::chrono::microseconds>(end - start)
            .count() /
        1000.0);
    printf("total time %lf[ms]\n", time);

    {
        #ifdef USE_HOGE
        std::ofstream ofs("HOGE_runtime.txt",std::ios::app);
        #elif defined(USE_CUFHEPP)
        std::ofstream ofs("cuFHEpp_runtime.txt",std::ios::app);
        #else
        std::ofstream ofs("CPU_runtime.txt",std::ios::app);
        #endif
        ofs<<static_cast<double>(
        std::chrono::duration_cast<std::chrono::microseconds>(end - init)
            .count() /
        1000.0)<<std::endl;
    }
}
