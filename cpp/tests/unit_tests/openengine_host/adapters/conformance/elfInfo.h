/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

//! Reads the dynamic symbol table and DT_NEEDED entries of an ELF64 shared object (A-6 checks of the conformance
//! suite). Little-endian ELF64 only (x86_64, aarch64).

#include <elf.h>

#include <cstring>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

namespace oeh::conformance
{

struct ElfInfo
{
    std::vector<std::string> exported; //!< Defined dynamic symbols with global/weak/unique binding and default
                                       //!< or protected visibility.
    std::vector<std::string> needed;   //!< DT_NEEDED.
};

inline std::optional<ElfInfo> readElf(std::string const& path, std::string& error)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        error = "cannot open " + path;
        return std::nullopt;
    }
    std::vector<char> f((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto const at = [&f](std::size_t off, std::size_t n) { return off <= f.size() && n <= f.size() - off; };
    if (!at(0, sizeof(Elf64_Ehdr)) || std::memcmp(f.data(), ELFMAG, SELFMAG) != 0 || f[EI_CLASS] != ELFCLASS64
        || f[EI_DATA] != ELFDATA2LSB)
    {
        error = path + " is not a little-endian ELF64 file";
        return std::nullopt;
    }
    Elf64_Ehdr eh;
    std::memcpy(&eh, f.data(), sizeof eh);
    if (eh.e_shentsize != sizeof(Elf64_Shdr)
        || !at(eh.e_shoff, static_cast<std::size_t>(eh.e_shnum) * sizeof(Elf64_Shdr)))
    {
        error = "bad section headers";
        return std::nullopt;
    }
    std::vector<Elf64_Shdr> sh(eh.e_shnum);
    std::memcpy(sh.data(), f.data() + eh.e_shoff, sh.size() * sizeof(Elf64_Shdr));
    auto const str = [&](Elf64_Shdr const& strtab, std::size_t off) -> std::string
    {
        if (off >= strtab.sh_size || !at(strtab.sh_offset, strtab.sh_size))
        {
            return {};
        }
        auto const* p = f.data() + strtab.sh_offset + off;
        return std::string(p, strnlen(p, strtab.sh_size - off));
    };
    ElfInfo info;
    bool sawDynsym = false;
    for (auto const& s : sh)
    {
        if (s.sh_type == SHT_DYNSYM && s.sh_link < sh.size() && s.sh_entsize == sizeof(Elf64_Sym)
            && at(s.sh_offset, s.sh_size))
        {
            sawDynsym = true;
            for (std::size_t i = 1; i < s.sh_size / sizeof(Elf64_Sym); ++i)
            {
                Elf64_Sym sym;
                std::memcpy(&sym, f.data() + s.sh_offset + i * sizeof(Elf64_Sym), sizeof sym);
                auto const bind = ELF64_ST_BIND(sym.st_info);
                auto const vis = ELF64_ST_VISIBILITY(sym.st_other);
                if (sym.st_shndx == SHN_UNDEF || (bind != STB_GLOBAL && bind != STB_WEAK && bind != STB_GNU_UNIQUE)
                    || (vis != STV_DEFAULT && vis != STV_PROTECTED) || ELF64_ST_TYPE(sym.st_info) == STT_SECTION)
                {
                    continue;
                }
                info.exported.push_back(str(sh[s.sh_link], sym.st_name));
            }
        }
        else if (s.sh_type == SHT_DYNAMIC && s.sh_link < sh.size() && at(s.sh_offset, s.sh_size))
        {
            for (std::size_t i = 0; i < s.sh_size / sizeof(Elf64_Dyn); ++i)
            {
                Elf64_Dyn d;
                std::memcpy(&d, f.data() + s.sh_offset + i * sizeof(Elf64_Dyn), sizeof d);
                if (d.d_tag == DT_NEEDED)
                {
                    info.needed.push_back(str(sh[s.sh_link], d.d_un.d_val));
                }
            }
        }
    }
    if (!sawDynsym)
    {
        error = "no .dynsym in " + path;
        return std::nullopt;
    }
    return info;
}

} // namespace oeh::conformance
