
mkdir -p build
cd build
cmake ..  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
# cmake ..  -DCMAKE_BUILD_TYPE=Debug
n_jobs=${1:-8}
make -j"$n_jobs"