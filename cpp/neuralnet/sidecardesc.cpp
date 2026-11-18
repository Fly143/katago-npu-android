#include "../neuralnet/sidecardesc.h"

#include <cctype>
#include <exception>
#include <string>

#include "../core/fileutils.h"
#include "../core/global.h"

namespace SidecarDesc {

  namespace {

    // Strict base-10 parse: the whole token must be a number. The upstream parser
    // reads with operator>>, which accepts trailing junk like "17abc"; being stricter
    // here keeps a corrupt sidecar from being silently misread.
    bool parseInt(const std::string& tok, int& out) {
      if(tok.empty()) return false;
      size_t i = 0;
      bool neg = false;
      if(tok[0] == '+' || tok[0] == '-') {
        neg = (tok[0] == '-');
        i = 1;
        if(i >= tok.size()) return false;
      }
      long long v = 0;
      for(; i < tok.size(); i++) {
        if(!isdigit((unsigned char)tok[i])) return false;
        v = v * 10 + (tok[i] - '0');
        if(v > 1000000000LL) return false;
      }
      out = (int)(neg ? -v : v);
      return true;
    }

  }  // namespace

  bool readHeader(const std::string& path, Header& out, std::string& err) {
    std::string text;
    std::string sha;
    try {
      FileUtils::uncompressAndLoadFileIntoString(path, "", text, &sha);
    }
    catch(const std::exception& e) {
      err = std::string("cannot read model file: ") + e.what();
      return false;
    }
    if(text.empty()) {
      err = "model file is empty";
      return false;
    }

    // The leading descriptor is whitespace-separated text; only the first four tokens
    // are needed and they sit before any binary payload, so stop after them.
    size_t pos = 0;
    std::string tok[4];
    for(int k = 0; k < 4; k++) {
      while(pos < text.size() && isspace((unsigned char)text[pos])) pos++;
      if(pos >= text.size()) {
        err = "model file has fewer than four leading descriptor fields";
        return false;
      }
      const size_t start = pos;
      while(pos < text.size() && !isspace((unsigned char)text[pos])) pos++;
      tok[k] = text.substr(start, pos - start);
    }

    Header h;
    if(tok[0].empty()) {
      err = "model name is empty";
      return false;
    }
    if(!parseInt(tok[1], h.version) || !parseInt(tok[2], h.numInputChannels) ||
       !parseInt(tok[3], h.numInputGlobalChannels)) {
      err = "leading descriptor fields are not all integers: " + tok[1] + " " + tok[2] + " " + tok[3];
      return false;
    }
    if(h.version < 0) {
      err = "model version is negative: " + tok[1];
      return false;
    }
    if(h.numInputChannels <= 0) {
      err = "numInputChannels must be positive, got " + tok[2];
      return false;
    }
    if(h.numInputGlobalChannels < 0) {
      err = "numInputGlobalChannels must not be negative, got " + tok[3];
      return false;
    }

    h.name = tok[0];
    out = h;
    return true;
  }

}  // namespace SidecarDesc