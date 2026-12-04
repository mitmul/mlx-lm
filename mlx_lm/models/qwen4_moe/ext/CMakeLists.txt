cmake_minimum_required(VERSION 3.27)
project(qprog LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import mlx, os; print(os.path.dirname(mlx.__path__[0] if hasattr(mlx, '__path__') else mlx.__file__))"
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE SITE_DIR)
set(MLX_ROOT "${SITE_DIR}/mlx")
find_package(MLX CONFIG REQUIRED PATHS "${MLX_ROOT}/share/cmake/MLX" NO_DEFAULT_PATH)

# The domain must be the one of mlx.core: the module takes and returns its arrays.
nanobind_add_module(_qprog NB_DOMAIN mlx qprog.cpp)
target_include_directories(_qprog PRIVATE "${MLX_ROOT}/include" "${MLX_ROOT}/include/metal_cpp")
target_link_libraries(_qprog PRIVATE mlx "-framework Metal" "-framework Foundation")
set_target_properties(_qprog PROPERTIES BUILD_RPATH "${MLX_ROOT}/lib" INSTALL_RPATH "${MLX_ROOT}/lib")
