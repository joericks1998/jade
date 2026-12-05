// The linker `jade build` runs: LLD with only its ELF and Mach-O drivers.
//
// A release ships this program as `ld.lld` on Linux and `ld64.lld` on macOS,
// in `<prefix>/lib/jade/`. LLD picks the driver from the name it was run as.
// It is built against the same static LLD and LLVM libraries as `jade`, so it
// needs nothing `jade` does not. See README.md.

#include "lld/Common/Driver.h"
#include "llvm/Support/raw_ostream.h"

LLD_HAS_DRIVER(elf)
LLD_HAS_DRIVER(macho)

int main(int argc, const char **argv) {
  lld::Result result = lld::lldMain(llvm::ArrayRef<const char *>(argv, argc), llvm::outs(),
                                    llvm::errs(),
                                    {{lld::Gnu, &lld::elf::link}, {lld::Darwin, &lld::macho::link}});
  return result.retCode;
}
