# zhihang_score_adapter

This isolated package converts final confirmed fusion tracks into the exact
official `custom_msgs/CategoryInfo` fixed arrays.  Default launch mode creates
only `/team/score/*` shadow publishers.  Official publishers require both
`enable_official_publish:=true` and the exact authorization token, and claim an
exclusive persistent latch before the first send.

Static records use `model_name=static_target`.  Each dynamic track consumes two
adjacent records ordered start then end, matching manual figure 5.4.  Empty,
over-capacity, non-finite, future-dated, tentative, or duplicate-ID results are
rejected without publishing.
