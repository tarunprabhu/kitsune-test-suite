set(TEST_INCS "${CMAKE_CURRENT_SOURCE_DIR}/include")

add_subdirectory(2mm)
add_subdirectory(3mm)
add_subdirectory(adi)
add_subdirectory(atax)
add_subdirectory(bicg)
# add_subdirectory(cholesky) # NYI: sub reductions
add_subdirectory(correlation)
add_subdirectory(covariance)
add_subdirectory(deriche)
add_subdirectory(doitgen)
add_subdirectory(durbin)
add_subdirectory(fdtd-2d)
add_subdirectory(floyd-warshall)
add_subdirectory(gemm)
add_subdirectory(gemver)
add_subdirectory(gesummv)
add_subdirectory(gramschmidt)
add_subdirectory(heat-3d)
add_subdirectory(jacobi-1d)
add_subdirectory(jacobi-2d)
add_subdirectory(lu) # TODO: NYI: Sub reduction
# add_subdirectory(ludcmp) # Causes compiler failure
add_subdirectory(mvt)
# add_subdirectory(nussinov) # As best as we can tell, this is not parallelizable
add_subdirectory(seidel-2d)
add_subdirectory(symm)
add_subdirectory(syr2k)
add_subdirectory(syrk)
# add_subdirectory(trisolv) # NYI: Sub reduction
add_subdirectory(trmm)

kitsune_lit_target(check-polybench)
