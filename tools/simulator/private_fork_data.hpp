// Temporary native branches inherit game memory, while owning their data cwd
// and archive file offsets. No gameplay fields or input semantics change.
#pragma once

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace th08_private_fork {

inline bool CopyFile(const char *name, const char *directory, bool required) {
    int source = open(name, O_RDONLY | O_CLOEXEC);
    if (source < 0) return !required && errno == ENOENT;
    char target[PATH_MAX];
    if (snprintf(target, sizeof(target), "%s/%s", directory, name) >= static_cast<int>(sizeof(target))) {
        close(source); return false;
    }
    int output = open(target, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (output < 0) { close(source); return false; }
    char buffer[16384];
    bool good = true;
    while (good) {
        ssize_t count = read(source, buffer, sizeof(buffer));
        if (count < 0 && errno == EINTR) continue;
        if (count < 0) { good = false; break; }
        if (!count) break;
        ssize_t at = 0;
        while (at < count) {
            ssize_t written = write(output, buffer + at, static_cast<size_t>(count-at));
            if (written < 0 && errno == EINTR) continue;
            if (written <= 0) { good = false; break; }
            at += written;
        }
    }
    if (close(output) != 0) good = false;
    close(source);
    return good;
}

inline bool ReopenReaders() {
    DIR *directory = opendir("/proc/self/fd");
    if (!directory) return false;
    std::vector<int> files;
    struct dirent *entry;
    while ((entry = readdir(directory)) != NULL) {
        char *end = NULL;
        long number = strtol(entry->d_name, &end, 10);
        if (!entry->d_name[0] || *end || number < 0 || number > INT_MAX) continue;
        struct stat info;
        if (fstat(static_cast<int>(number), &info) == 0 && S_ISREG(info.st_mode)) files.push_back(static_cast<int>(number));
    }
    closedir(directory);
    for (size_t i = 0; i < files.size(); ++i) {
        int original = files[i];
        int flags = fcntl(original, F_GETFL);
        int descriptorFlags = fcntl(original, F_GETFD);
        // Refuse shared writable regular files, including a still-connected
        // mailbox. Callers must disconnect before parking a template.
        if (flags < 0 || descriptorFlags < 0 || (flags & O_ACCMODE) != O_RDONLY) {
            fprintf(stderr, "fork-private-data: writable or invalid inherited regular fd %d\n", original);
            return false;
        }
        off_t position = lseek(original, 0, SEEK_CUR);
        if (position < 0) return false;
        char path[64];
        snprintf(path, sizeof(path), "/proc/self/fd/%d", original);
        int copy = open(path, O_RDONLY | O_CLOEXEC);
        if (copy < 0) return false;
        bool good = lseek(copy, position, SEEK_SET) == position && dup2(copy, original) == original;
        close(copy);
        if (!good || fcntl(original, F_SETFD, descriptorFlags) < 0) return false;
    }
    return true;
}

inline bool Prepare() {
    const char *driver = getenv("SDL_AUDIODRIVER");
    if (!driver || strcmp(driver, "dummy") != 0) return false;
    unsigned char config[61];
    int input = open("th08.cfg", O_RDONLY | O_CLOEXEC);
    if (input < 0) return false;
    ssize_t count = read(input, config, sizeof(config));
    close(input);
    if (count != 60 || config[0x1F] || config[0x20] || config[0x27] || config[0x28]) return false;
    char parent[PATH_MAX], destination[PATH_MAX];
    if (!getcwd(parent, sizeof(parent))) return false;
    if (snprintf(destination, sizeof(destination), "%s/fork-private-%ld", parent, static_cast<long>(getpid())) >= static_cast<int>(sizeof(destination))) return false;
    if (mkdir(destination, 0700) != 0) return false;
    const char *archives[] = {"th08.dat", "thbgm.dat"};
    for (size_t i = 0; i < 2; ++i) {
        char source[PATH_MAX], target[PATH_MAX];
        if (snprintf(source, sizeof(source), "%s/%s", parent, archives[i]) >= static_cast<int>(sizeof(source)) ||
            snprintf(target, sizeof(target), "%s/%s", destination, archives[i]) >= static_cast<int>(sizeof(target))) return false;
        if (symlink(source, target) != 0) return false;
    }
    if (!CopyFile("th08.cfg", destination, true) || !CopyFile("score.dat", destination, false) ||
        !CopyFile("modern-files.txt", destination, false)) return false;
    if (!ReopenReaders()) return false;
    return chdir(destination) == 0;
}

} // namespace th08_private_fork
