#pragma once

#include <exception>
#include <string>

#include "configs.cuh"

#ifndef EP_STATIC_ASSERT
#define EP_STATIC_ASSERT(cond, reason) static_assert(cond, reason)
#endif

class EPException : public std::exception {
private:
    std::string message = {};

public:
    explicit EPException(const char* name, const char* file, const int line, const std::string& error) {
        message = std::string("Failed: ") + name + " error " + file + ":" + std::to_string(line) + " '" + error + "'";
    }

    const char* what() const noexcept override { return message.c_str(); }
};

#ifndef MUSA_CHECK
#define MUSA_CHECK(cmd)                                                           \
    do {                                                                          \
        musaError_t e = (cmd);                                                    \
        if (e != musaSuccess) {                                                   \
            throw EPException("MUSA", __FILE__, __LINE__, musaGetErrorString(e)); \
        }                                                                         \
    } while (0)
#endif

#ifndef MU_CHECK
#define MU_CHECK(cmd)                                                            \
    do {                                                                         \
        MUresult e = (cmd);                                                      \
        if (e != MUSA_SUCCESS) {                                                 \
            const char* error_str = NULL;                                        \
            muGetErrorString(e, &error_str);                                     \
            throw EPException("MU", __FILE__, __LINE__, std::string(error_str)); \
        }                                                                        \
    } while (0)
#endif

#ifndef EP_HOST_ASSERT
#define EP_HOST_ASSERT(cond)                                           \
    do {                                                               \
        if (not(cond)) {                                               \
            throw EPException("Assertion", __FILE__, __LINE__, #cond); \
        }                                                              \
    } while (0)
#endif

#ifndef EP_DEVICE_ASSERT
#define EP_DEVICE_ASSERT(cond)                                                             \
//     do {                                                                                   \
//         if (not(cond)) {                                                                   \
//             printf("Assertion failed: %s:%d, condition: %s\n", __FILE__, __LINE__, #cond); \
//             asm("trap;");                                                                  \
//         }                                                                                  \
//     } while (0)
#endif

#ifndef CHECK_MCCL
#define CHECK_MCCL(cmd)                                              \
  do {                                                               \
    mcclResult_t r = (cmd);                                          \
    if (r != mcclSuccess) {                                          \
      fprintf(stderr, "MCCL error %s:%d '%s'\n", __FILE__, __LINE__, \
              mcclGetErrorString(r));                                \
      exit(EXIT_FAILURE);                                            \
    }                                                                \
  } while (0)
#endif
