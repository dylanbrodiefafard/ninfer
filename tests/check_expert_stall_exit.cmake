execute_process(
  COMMAND ${TEST_LAUNCHER} "${TEST_BINARY}" "${STALL_MODE}"
  RESULT_VARIABLE status
  OUTPUT_VARIABLE output
  ERROR_VARIABLE error
  TIMEOUT 70)

# The outer timeout only stops a broken test. Measure the watchdog from the child's injection
# marker, not from runtime and card initialization in a fresh process.
string(REGEX MATCH "stall injection armed\n.*stall injection elapsed: ([0-9]+) ms" timing "${error}")
set(elapsed_ms "${CMAKE_MATCH_1}")
if(NOT status STREQUAL "70" OR NOT timing OR elapsed_ms LESS 14000 OR elapsed_ms GREATER_EQUAL 20000 OR
   NOT error MATCHES "expert helper stalled in ${STALL_PHASE}: no progress for 1[5-9][.][0-9]+ s; outstanding helpers: ${STALL_HELPERS}\n")
  message(FATAL_ERROR "${STALL_MODE}: expected a prompt status 70 from ${STALL_PHASE}, got ${status}\n${output}${error}")
endif()
message(STATUS "${error}")
