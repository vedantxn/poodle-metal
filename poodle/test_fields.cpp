#include "poodle-fields.h"

#include <cassert>

int main() {
    poodle_fields f;
    f.parse(R"(Serialize latitude=51.51, enabled=true, regions=["UK", "EU"].)");
    assert(f.propose(R"({"lat)") == R"({"latitude": 51.51, "enabled": true, "regions": ["UK", "EU"]})");
    assert(f.propose(R"({"latitude":51)") == R"({"latitude":51.51,"enabled":true,"regions":["UK", "EU"]})");
    assert(f.propose(R"({"enabled": )").empty()); // reordered
    assert(f.propose(R"({"latitude": 55)").empty()); // changed value
    assert(f.propose(R"({"latitude": 51.51, "enabled": false)").empty());
    assert(f.propose(R"({"la)").size() > 0);
    assert(f.propose(R"({")").empty());
    assert(f.propose("plain prose").empty());
    f.parse(R"(Use "rate": -2.1e3; "note": "a, b\"c"; "color": null.)");
    assert(f.propose(R"({"settings": {"rate": )") ==
           R"({"settings": {"rate": -2.1e3, "note": "a, b\"c", "color": null}})");
    f.parse("rows: 2\nwidth: 9\ncolor: \"red\"");
    assert(f.propose(R"({"rows": 2)") == R"({"rows": 2, "width": 9, "color": "red"})");
    f.parse(R"(temperature is 21, sensors is {"a": ["}", 1]})");
    assert(f.propose(R"({"tem)") == R"({"temperature": 21, "sensors": {"a": ["}", 1]}})");
    for (const char * rejected : {"x=2, x=3", "a is fine, b is good", "size=3", "x=1, y=[",
                                  "x: 1, y: 02", "x=2, y=3cm", "a=1, b=2.3.4", "x=1, y=\"oops", ""}) {
        f.parse(rejected);
        assert(f.compact.empty() && f.spaced.empty());
    }
    f.parse(std::string(16385, ' ') + "a=2,b=3");
    assert(f.compact.empty() && f.spaced.empty());
}
