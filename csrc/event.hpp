#include "torch_musa/csrc/aten/musa/MUSAContext.h"
#include <memory>

#include "kernels/exception.cuh"
namespace at {
  namespace musa {
    using namespace c10::musa;
    static musaDataType  ScalarTypeToMusaDataType(const c10::ScalarType& scalar_type){
      switch (scalar_type) {
      case c10::ScalarType::BFloat16:
        return MUSA_R_16BF;
      case c10::ScalarType::Float8_e4m3fn:
        return MUSA_R_8F_E4M3;
      case c10::ScalarType::Float8_e5m2:
        return MUSA_R_8F_E5M2;
      default:
          EP_HOST_ASSERT(0);  
      }
    }
  }
}

namespace deep_ep {

struct EventHandle {
    std::shared_ptr<torch::Event> event;

    EventHandle() {
        event = std::make_shared<torch::Event>(torch::kMUSA);
        event->record(at::musa::getCurrentMUSAStream());
    }

    explicit EventHandle(const at::musa::MUSAStream& stream) {
        event = std::make_shared<torch::Event>(torch::kMUSA);
        event->record(stream);
    }

    EventHandle(const EventHandle& other) = default;

    void current_stream_wait() const { at::musa::getCurrentMUSAStream().unwrap().wait(*event); }
};

torch::Event create_event(const at::musa::MUSAStream& s) {
    auto event = torch::Event(torch::kMUSA);
    event.record(s);
    return event;
}

void stream_wait(const at::musa::MUSAStream& s_0, const at::musa::MUSAStream& s_1) {
    EP_HOST_ASSERT(s_0.id() != s_1.id());
    s_0.unwrap().wait(create_event(s_1));
}

void stream_wait(const at::musa::MUSAStream& s, const EventHandle& event) {
    s.unwrap().wait(*event.event);
}

}  // namespace deep_ep
