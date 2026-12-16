set(TEST_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/XSEInferTest.cpp
)

find_package(Glog REQUIRED)

add_executable(XSEInferTest ${TEST_SOURCES})

target_include_directories(XSEInferTest PRIVATE
    ${CMAKE_SOURCE_DIR}/backends/xse/src
    ${CMAKE_SOURCE_DIR}/backends/src
    ${CMAKE_SOURCE_DIR}/include
    ${GLOG_INCLUDE_DIRS}
    ${XSE_DIR}/include
)

target_link_libraries(XSEInferTest PRIVATE
    neuriplo
    ${GLOG_LIBRARIES}
    GTest::gtest
    GTest::gtest_main
    glog::glog
)

add_test(NAME XSEInferTest COMMAND XSEInferTest)