#pragma once

// Optional observer transport. No game fields, resources or RNG are written.
bool SimEncodeObservation(unsigned previous, unsigned cooldown, unsigned horizon,
                          float margin, float aim, float targetY, unsigned mode,
                          float *output);
void SimWriteNativeStatus(unsigned *output);
void HandleSimObservation(char *args);
