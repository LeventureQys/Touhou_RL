#pragma once
namespace th08 { namespace modern { namespace rlharness {
void HandleSimSequence(char *args);
void HandleSimShared(char *args);
void HandleSimStatus(char *args);
bool CopySimFields(unsigned *fields);
}}}
