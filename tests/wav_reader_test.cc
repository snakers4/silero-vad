#include <cstdio>
#include <iostream>

#include "wav.h"

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: wav_reader_test <temporary WAV path>\n";
    return 2;
  }

  const float pcm[] = {-2147483648.0f, -1073741824.0f, 0.0f, 1073741824.0f};
  const float expected[] = {-1.0f, -0.5f, 0.0f, 0.5f};
  wav::WavWriter(pcm, 4, 1, 16000, 32).Write(argv[1]);
  wav::WavReader reader(argv[1]);
  std::remove(argv[1]);
  if (reader.num_samples() != 4) return 1;
  for (int i = 0; i < reader.num_samples(); ++i) {
    if (reader.data()[i] != expected[i]) {
      std::cerr << "PCM32 sample " << i << ": expected " << expected[i]
                << ", got " << reader.data()[i] << '\n';
      return 1;
    }
  }
  return 0;
}
