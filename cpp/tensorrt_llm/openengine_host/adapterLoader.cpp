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

#include "tensorrt_llm/openengine_host/adapterLoader.h"

#include <openssl/evp.h>

#include <array>
#include <cstdio>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <memory>

namespace tensorrt_llm::oehost
{

nlohmann::json LoadedAdapter::describe() const
{
    return {{"path", path}, {"sha256", sha256}, {"name", name}, {"version", version}, {"abi_major", abiMajor},
        {"abi_minor", abiMinor}};
}

std::string besideExecutable(std::string const& fileName)
{
    std::error_code ec;
    auto const exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec)
    {
        return fileName;
    }
    return (exe.parent_path() / fileName).string();
}

std::string sha256OfFile(std::string const& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        throw AdapterLoadError("cannot read " + path);
    }
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), &EVP_MD_CTX_free);
    if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1)
    {
        throw AdapterLoadError("SHA-256 is not available");
    }
    std::array<char, 1 << 16> buf{};
    while (in)
    {
        in.read(buf.data(), buf.size());
        if (in.gcount() > 0)
        {
            EVP_DigestUpdate(ctx.get(), buf.data(), static_cast<std::size_t>(in.gcount()));
        }
    }
    std::array<unsigned char, EVP_MAX_MD_SIZE> md{};
    unsigned int len = 0;
    EVP_DigestFinal_ex(ctx.get(), md.data(), &len);
    std::string hex;
    char two[3];
    for (unsigned int i = 0; i < len; ++i)
    {
        std::snprintf(two, sizeof(two), "%02x", md[i]);
        hex += two;
    }
    return hex;
}

LoadedAdapter loadAdapter(std::string const& path, std::string const& config, oeh_host const* host)
{
    LoadedAdapter out;
    std::error_code ec;
    auto const absolute = std::filesystem::absolute(path, ec);
    out.path = ec ? path : absolute.string();
    out.sha256 = sha256OfFile(out.path);
    out.library = ::dlopen(out.path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (out.library == nullptr)
    {
        char const* why = ::dlerror();
        throw AdapterLoadError("cannot load adapter " + out.path + ": " + (why != nullptr ? why : "dlopen failed"));
    }
    auto const create = reinterpret_cast<oeh_adapter_create_fn>(::dlsym(out.library, OEH_ADAPTER_CREATE_SYMBOL));
    if (create == nullptr)
    {
        throw AdapterLoadError("adapter " + out.path + " does not export " OEH_ADAPTER_CREATE_SYMBOL);
    }
    oeh_bytes err{};
    oeh_bytes const cfg{reinterpret_cast<std::uint8_t const*>(config.data()), config.size()};
    out.table = create(OEH_ABI_MAJOR, cfg, host, &err);
    if (out.table == nullptr)
    {
        std::string const why(reinterpret_cast<char const*>(err.data), err.data != nullptr ? err.len : 0);
        throw AdapterLoadError("adapter " + out.path + " failed to start: " + (why.empty() ? "no reason given" : why));
    }
    if (out.table->abi_major != OEH_ABI_MAJOR)
    {
        throw AdapterLoadError("adapter " + out.path + " implements ABI " + std::to_string(out.table->abi_major)
            + ", this host implements " + std::to_string(OEH_ABI_MAJOR));
    }
    if (out.table->struct_size < sizeof(oeh_adapter))
    {
        throw AdapterLoadError("adapter " + out.path + " has a function table of "
            + std::to_string(out.table->struct_size) + " bytes, at least " + std::to_string(sizeof(oeh_adapter))
            + " expected");
    }
    out.name = out.table->name != nullptr ? out.table->name : "";
    out.version = out.table->version != nullptr ? out.table->version : "";
    out.abiMajor = out.table->abi_major;
    out.abiMinor = out.table->abi_minor;
    return out;
}

void releaseAdapter(LoadedAdapter& adapter) noexcept
{
    if (adapter.table != nullptr && adapter.table->destroy != nullptr)
    {
        adapter.table->destroy(adapter.table->self);
    }
    adapter.table = nullptr;
}

} // namespace tensorrt_llm::oehost
