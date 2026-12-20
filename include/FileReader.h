#ifndef FILEREADER_H
#define FILEREADER_H

#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <string>
#include <stdexcept>

using std::string;

class FileReader {
    private:
        char* filename;
        char* ptr;
        struct stat sb;

    public:
        FileReader(char* f, void* pPos = NULL): filename(f) {
            int fd = open(filename, O_RDONLY);
            if (fd<0) throw std::runtime_error("cannot open input file");
            if (fstat(fd,&sb) || sb.st_size<=0) {
                ::close(fd);
                throw std::runtime_error("invalid input size");
            }
            ptr = static_cast<char*>(mmap(
                pPos, sb.st_size, PROT_READ, MAP_SHARED, fd, 0));
            ::close(fd);
            if (ptr==MAP_FAILED) throw std::runtime_error("input mapping failed");
        }
        ~FileReader() { close(); }

        void close() {
            if (ptr != MAP_FAILED)
                munmap(ptr, sb.st_size);
        }

        inline char* getPtr     () const { return ptr; }
        inline void* getFileEnd () const { return (void*)(ptr+sb.st_size); }
        inline off_t getFileSize() const { return sb.st_size; }
};

#endif
