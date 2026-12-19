/* lora/library.cpp -- see library.h. */
#include "lora/library.h"
#include "lora/adapter.h"
#include "rad_internal.h"

#include <algorithm>
#include <cctype>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace rad {
namespace lora {

bool valid_name(const std::string& n) {
    if (n.empty() || n.size() > 200 || n[0] == '/' || n[0] == '.') return false;
    if (n.find("..") != std::string::npos || n.find("//") != std::string::npos) return false;
    for (char c : n)
        if (!(std::isalnum((unsigned char)c) || c == '_' || c == '-' || c == '.' || c == '/' ||
              c == ' ' || c == '(' || c == ')' || c == '+' || c == ','))
            return false;
    return true;
}

std::string discovered_path(const std::string& dir, const std::string& name) {
    if (dir.empty() || !valid_name(name)) return {};
    std::error_code ec;
    const auto root = std::filesystem::canonical(dir, ec);
    if (ec) return {};
    const auto file = std::filesystem::canonical(root / (name + ".safetensors"), ec);
    if (ec || !std::filesystem::is_regular_file(file, ec)) return {};
    const auto relative = file.lexically_relative(root);
    if (relative.empty() || *relative.begin() == "..") return {};
    return file.string();
}

std::map<std::string, std::string> discovered_adapters(const std::string& directory) {
    std::map<std::string, std::string> n;
    if (!directory.empty()) {
        /* Two levels: the directory and its subdirectories, as a UI's lora folder is laid out. */
        std::vector<std::string> dirs{ "" };
        for (size_t i = 0; i < dirs.size(); ++i) {
            const std::string rel = dirs[i];
            DIR* d = opendir((directory + "/" + rel).c_str());
            if (!d) continue;
            while (dirent* e = readdir(d)) {
                const std::string fn = e->d_name;
                if (fn.empty() || fn[0] == '.') continue;
                const std::string p = rel + fn;
                struct stat sb{};
                if (stat((directory + "/" + p).c_str(), &sb) != 0) continue;
                if (S_ISDIR(sb.st_mode)) { if (rel.empty()) dirs.push_back(p + "/"); continue; }
                const size_t k = fn.size();
                if (k > 12 && fn.compare(k - 12, 12, ".safetensors") == 0) {
                    const std::string stem = p.substr(0, p.size() - 12);
                    std::string path = discovered_path(directory, stem);
                    if (!path.empty()) n.emplace(stem, std::move(path));
                }
            }
            closedir(d);
        }
    }
    return n;
}

/* Read on every listing, as the directory is. */
static Json sidecar(const std::string& adapter) {
    constexpr size_t max_bytes = 1u << 20;
    std::filesystem::path p(adapter);
    if (p.extension() != ".safetensors") return {};
    const std::filesystem::path dir = p.parent_path();
    p.replace_extension(".metadata.json");
    std::error_code ec;
    const auto root = std::filesystem::canonical(dir, ec);
    if (ec) return {};
    const auto canon = std::filesystem::canonical(p, ec);
    if (ec) return {};
    const auto rel = canon.lexically_relative(root);
    if (rel.empty() || *rel.begin() == "..") {
        RAD_WARN("lora: %s resolves outside its adapter directory; listed without its metadata",
                 p.c_str());
        return {};
    }
    const int fd = ::open(canon.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return {};
    struct stat sb{};
    if (::fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode)) {
        ::close(fd);
        return {};
    }
    if (sb.st_size > (off_t)max_bytes) {
        ::close(fd);
        RAD_WARN("lora: %s is over %zu bytes; listed without its metadata", p.c_str(), max_bytes);
        return {};
    }
    std::string text;
    if (sb.st_size > 0) text.reserve((size_t)sb.st_size);
    char buf[16384];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return {};
        }
        if (n == 0) break;
        if (text.size() + (size_t)n > max_bytes) {
            ::close(fd);
            RAD_WARN("lora: %s is over %zu bytes; listed without its metadata", p.c_str(),
                     max_bytes);
            return {};
        }
        text.append(buf, (size_t)n);
    }
    ::close(fd);
    Json j = Json::parse_container(text);
    if (!j.is_object()) {
        RAD_WARN("lora: %s is not a JSON object; listed without its metadata", p.c_str());
        return {};
    }
    return j;
}

Json listing(const std::map<std::string, std::string>& adapters) {
    Json data = Json::array();
    for (const auto& [name, path] : adapters) {
        Json entry = { { "id", name }, { "object", "lora" } };
        /* The largest rank among its modules, which max_lora_rank on the card bounds; left out of
         * a file this engine cannot read as an adapter. */
        AdapterFile file;
        std::string why;
        if (file.open(path, &why) == RAD_OK) {
            int64_t rank = 0;
            for (const FileModule& m : file.modules()) rank = std::max(rank, rank_bound(m));
            entry["rank"] = rank;
        }
        if (Json metadata = sidecar(path); !metadata.is_null()) entry["metadata"] = std::move(metadata);
        data.push_back(std::move(entry));
    }
    return data;
}

}  /* namespace lora */
}  /* namespace rad */
