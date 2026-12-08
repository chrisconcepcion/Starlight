#include "media/decode/decode.h"

namespace starlight::media::decode {

Image decode_image(std::span<const std::uint8_t>, const Policy&) {
  throw Error(ErrorKind::BudgetExceeded,
              "media decode unavailable: Starlight built without FFMPEG (STARLIGHT_HAVE_FFMPEG=OFF)");
}

Video decode_video(std::span<const std::uint8_t>, const Policy&, double, int, int) {
  throw Error(ErrorKind::BudgetExceeded,
              "media decode unavailable: Starlight built without FFMPEG (STARLIGHT_HAVE_FFMPEG=OFF)");
}

}
