#include "poodle.h"
#include <cassert>

int main() {
    setenv("POODLE_K","8192",1);
    setenv("POODLE_ADAPT","1",1);
    poodle_draft shortlist;
    assert(shortlist.width==8192);
    for (int expected : {16384,32768,0}) {
        shortlist.feedback(0,7);
        shortlist.feedback(1,7);
        assert(shortlist.width==expected);
    }
    for (int expected : {32768,16384,8192,8192}) {
        for (int i=0; i<3; ++i) { shortlist.feedback(7,7); }
        assert(shortlist.width==expected);
    }
    setenv("POODLE_STATIC","1",1);
    poodle_draft fixed;
    for (int i=0; i<8; ++i) { fixed.feedback(0,7); }
    assert(fixed.width==8192);
    poodle_policy policy;
    for (int i=0; i<2; ++i) {
        policy.begin_us=1000;
        policy.drafted_us=9000;
        policy.offered=7;
        policy.update(0,69000,false,true);
    }
    assert(policy.skip() && policy.skip() && !policy.skip());
    policy={};
    for (int i=0; i<2; ++i) {
        policy.begin_us=1000;
        policy.drafted_us=9000;
        policy.offered=7;
        policy.update(7,65000,false,true);
    }
    assert(policy.limit(15,false)==15 && policy.limit(7,false)==7 && policy.limit(3,true)==3);
    policy = {};
    auto learn = [&](int kept, int offered, int elapsed) {
        policy.begin_us = 1000;
        policy.drafted_us = 9000;
        policy.offered = offered;
        policy.update(kept, 1000+elapsed, false, true, true);
    };
    assert(policy.choose(15, false) == 7);
    learn(0, 7, 69000);
    learn(0, 7, 69000);
    assert(policy.choose(15, false) == 0);
    assert(policy.seen[1] == 0);
    policy = {};
    for (int i = 0; i < 6; ++i) { learn(3, 7, 66000); }
    assert(policy.choose(15, false) == 3);
    policy = {};
    for (int i = 0; i < 8; ++i) { learn(7, 7, 66000); }
    assert(policy.choose(15, true) == 15);
    assert(policy.choose(7, true) == 7);
    assert(!policy.skip());
}
