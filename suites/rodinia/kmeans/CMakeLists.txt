include(KitsuneTestSuite)

set(CMDARGS -i "%S/kmeans.in")
set(DATA kmeans.in)
set(EPSILON 1E-5)
set(REFOUT kmeans.ref.dat)
set(REFKIND FP)
kitsune_multisource(kmeans targets EXECUTABLE)

foreach (target IN LISTS targets)
  target_sources(${target} PUBLIC
    cluster.c
    getopt.c
    kmeans.c
    kmeans_clustering.c)
  target_compile_options(${target} PUBLIC ${KITSUNE_C_FLAGS})
  target_link_options(${target} PUBLIC ${KITSUNE_LINKER_FLAGS})
  target_link_libraries(${target} PUBLIC m)
endforeach ()

kitsune_lit_target(check-kmeans)
