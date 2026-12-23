
mkdir -p build
cd build
cmake ..  -DCMAKE_BUILD_TYPE=Release
# cmake ..  -DCMAKE_BUILD_TYPE=Debug
n_jobs=${1:-8}
make -j"$n_jobs"