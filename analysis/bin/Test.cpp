#include "ExaCA.hpp"
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string>

// Test ExaCA kokkos, MPI init and file reading
int main(int argc, char *argv[]) {

    // Initialize MPI and obtain MPI rank
    int id;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &id);

    // Initialize Kokkos
    Kokkos::initialize(argc, argv);
    {
        // Attempt to read the input file specified on the command line
        std::string filename_in = argv[1];
        std::ifstream input_data_stream(filename_in);
        nlohmann::json input_data = nlohmann::json::parse(input_data_stream);
        std::string filename_out = input_data["Printing"]["OutputFile"];
        if (id == 0)
            std::cout << "Read input file " << filename_in << ": associated output file is " << filename_out
                      << std::endl;
    }

    // Finalize Kokkos
    Kokkos::finalize();

    // Finalize MPI
    MPI_Finalize();

    return 0;
}
