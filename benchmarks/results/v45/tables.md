# JEPA v4.5 逐项评测表

表内次数均按首次 / 持续成功排列。组合指冻结的 v4.4 physical_skills。

## 双主对照

净变化与区间以百分点计。区间按任务聚类重采样，逐布局 p 来自双侧精确 McNemar，任务级 p 来自整任务符号翻转。

|策略|对照|指标|赢 / 输|净变化|95% 区间|逐布局 p|任务级 p|
|---|---|---|---:|---:|---:|---:|---:|
|v4.5|v41|首次|4 / 16|-3.75|-8.75 至 0.00|0.0118179|0.1406|
|v4.5|v41|持续|29 / 14|+4.69|-2.19 至 12.19|0.0315395|0.2493|
|v4.5|v42|首次|17 / 17|+0.00|-6.25 至 6.56|1|1.0000|
|v4.5|v42|持续|48 / 16|+10.00|2.19 至 18.44|7.73308e-05|0.0270|
|v4.5|v43|首次|17 / 8|+2.81|-1.88 至 9.06|0.107752|0.5000|
|v4.5|v43|持续|19 / 9|+3.12|-0.94 至 9.06|0.0871586|0.3984|
|v4.5|v44|首次|9 / 11|-0.62|-3.44 至 1.88|0.823803|0.8359|
|v4.5|v44|持续|12 / 10|+0.62|-1.25 至 2.81|0.831812|0.7812|
|v4.5|combo|首次|5 / 9|-1.25|-3.75 至 0.62|0.42395|0.5000|
|v4.5|combo|持续|8 / 8|+0.00|-1.56 至 1.56|1|1.0000|
|组合|v41|首次|0 / 8|-2.50|-6.25 至 -0.31|0.0078125|0.1250|
|组合|v41|持续|23 / 8|+4.69|-1.25 至 11.56|0.0106738|0.2070|
|组合|v42|首次|14 / 10|+1.25|-4.06 至 7.81|0.541256|0.8047|
|组合|v42|持续|43 / 11|+10.00|2.50 至 18.44|1.40131e-05|0.0220|
|组合|v43|首次|16 / 3|+4.06|-0.94 至 10.94|0.00442505|0.4375|
|组合|v43|持续|12 / 2|+3.12|-0.31 至 8.75|0.0129395|0.3125|
|组合|v44|首次|4 / 2|+0.62|-1.25 至 2.81|0.6875|0.7500|
|组合|v44|持续|4 / 2|+0.62|-1.25 至 2.81|0.6875|0.7500|

## 两起点消融与鲁棒性

每个随机流含 40 项。开爪及低摩擦对照保留未触发扰动或未发生脱抓的回合。

|配置|510|511|合计|
|---|---:|---:|---:|
|full|23 / 22|27 / 25|50 / 47|
|v41|27 / 22|27 / 23|54 / 45|
|v42|25 / 18|24 / 19|49 / 37|
|v43|23 / 22|26 / 23|49 / 45|
|v44|26 / 24|24 / 22|50 / 46|
|combo|26 / 24|26 / 24|52 / 48|
|physical_only|27 / 22|27 / 23|54 / 45|
|no_recovery|25 / 24|26 / 24|51 / 48|
|no_fusion|23 / 22|27 / 25|50 / 47|
|no_physical|23 / 22|27 / 25|50 / 47|
|no_benefit|23 / 22|26 / 24|49 / 46|
|no_fine|24 / 22|27 / 25|51 / 47|
|no_bottle|23 / 22|27 / 25|50 / 47|
|no_book|24 / 22|27 / 25|51 / 47|
|no_release|25 / 20|28 / 24|53 / 44|
|no_insert|23 / 22|27 / 25|50 / 47|
|delay|23 / 21|22 / 20|45 / 41|
|delay_v41|24 / 20|24 / 20|48 / 40|
|delay_v42|24 / 19|21 / 16|45 / 35|
|delay_v43|23 / 21|24 / 21|47 / 42|
|delay_v44|25 / 22|25 / 21|50 / 43|
|delay_combo|24 / 21|24 / 20|48 / 41|
|slip|4 / 4|6 / 6|10 / 10|
|slip_v41|13 / 11|18 / 17|31 / 28|
|slip_v42|14 / 14|17 / 15|31 / 29|
|slip_v43|10 / 10|13 / 13|23 / 23|
|slip_v44|15 / 15|14 / 14|29 / 29|
|slip_combo|13 / 12|18 / 17|31 / 29|
|slip_no_benefit|5 / 5|8 / 8|13 / 13|
|friction|28 / 26|31 / 27|59 / 53|
|friction_v41|28 / 23|29 / 25|57 / 48|
|friction_v42|28 / 21|27 / 21|55 / 42|
|friction_v43|26 / 24|29 / 27|55 / 51|
|friction_v44|29 / 26|29 / 26|58 / 52|
|friction_combo|28 / 25|29 / 26|57 / 51|
|friction_no_recovery|28 / 26|29 / 25|57 / 51|

## 40 项任务

每个策略每项 8 个起点。

|任务|v4.1|v4.2|v4.3|v4.4|组合|v4.5|指令|
|---|---:|---:|---:|---:|---:|---:|---|
|libero_10:0|8 / 8|8 / 7|8 / 7|8 / 8|8 / 8|8 / 8|put both the alphabet soup and the tomato sauce in the basket|
|libero_10:1|5 / 5|5 / 5|5 / 5|5 / 5|5 / 5|5 / 5|put both the cream cheese box and the butter in the basket|
|libero_10:2|7 / 0|7 / 0|7 / 6|7 / 7|7 / 7|7 / 7|turn on the stove and put the moka pot on it|
|libero_10:3|3 / 3|2 / 2|2 / 2|2 / 2|2 / 2|1 / 1|put the black bowl in the bottom drawer of the cabinet and close it|
|libero_10:4|5 / 5|5 / 5|5 / 5|6 / 6|5 / 5|5 / 5|put the white mug on the left plate and put the yellow and white mug on the right plate|
|libero_10:5|6 / 0|6 / 0|0 / 0|6 / 0|6 / 0|3 / 0|pick up the book and place it in the back compartment of the caddy|
|libero_10:6|7 / 7|8 / 5|7 / 7|7 / 7|7 / 7|7 / 7|put the white mug on the plate and put the chocolate pudding to the right of the plate|
|libero_10:7|6 / 6|5 / 5|5 / 5|6 / 6|6 / 6|7 / 7|put both the alphabet soup and the cream cheese box in the basket|
|libero_10:8|0 / 0|0 / 0|0 / 0|0 / 0|0 / 0|0 / 0|put both moka pots on the stove|
|libero_10:9|0 / 0|0 / 0|0 / 0|0 / 0|0 / 0|0 / 0|put the yellow and white mug in the microwave and close it|
|libero_goal:0|6 / 6|7 / 7|6 / 6|6 / 6|6 / 6|6 / 6|open the middle drawer of the cabinet|
|libero_goal:1|8 / 7|8 / 7|8 / 7|8 / 7|8 / 7|8 / 7|put the bowl on the stove|
|libero_goal:2|8 / 2|8 / 2|8 / 5|8 / 5|8 / 5|8 / 6|put the wine bottle on top of the cabinet|
|libero_goal:3|0 / 0|0 / 0|0 / 0|0 / 0|0 / 0|0 / 0|open the top drawer and put the bowl inside|
|libero_goal:4|7 / 7|7 / 5|7 / 7|8 / 8|7 / 7|7 / 7|put the bowl on top of the cabinet|
|libero_goal:5|0 / 0|0 / 0|0 / 0|0 / 0|0 / 0|0 / 0|push the plate to the front of the stove|
|libero_goal:6|8 / 8|2 / 1|8 / 8|8 / 8|8 / 8|8 / 8|put the cream cheese in the bowl|
|libero_goal:7|4 / 4|6 / 6|4 / 4|4 / 4|4 / 4|4 / 4|turn on the stove|
|libero_goal:8|8 / 3|8 / 5|8 / 8|8 / 8|8 / 8|8 / 8|put the bowl on the plate|
|libero_goal:9|7 / 1|7 / 1|8 / 1|7 / 1|7 / 1|7 / 1|put the wine bottle on the rack|
|libero_object:0|8 / 8|8 / 8|8 / 8|8 / 8|8 / 8|8 / 8|pick up the alphabet soup and place it in the basket|
|libero_object:1|8 / 8|8 / 8|0 / 0|8 / 8|8 / 8|8 / 8|pick up the cream cheese and place it in the basket|
|libero_object:2|0 / 0|0 / 0|0 / 0|0 / 0|0 / 0|0 / 0|pick up the salad dressing and place it in the basket|
|libero_object:3|8 / 8|8 / 8|8 / 8|8 / 8|8 / 8|8 / 8|pick up the bbq sauce and place it in the basket|
|libero_object:4|0 / 0|0 / 0|0 / 0|0 / 0|0 / 0|0 / 0|pick up the ketchup and place it in the basket|
|libero_object:5|8 / 8|8 / 8|8 / 8|8 / 8|8 / 8|8 / 8|pick up the tomato sauce and place it in the basket|
|libero_object:6|8 / 8|8 / 8|8 / 8|8 / 8|8 / 8|8 / 8|pick up the butter and place it in the basket|
|libero_object:7|0 / 0|0 / 0|0 / 0|0 / 0|0 / 0|0 / 0|pick up the milk and place it in the basket|
|libero_object:8|8 / 8|8 / 8|8 / 8|8 / 8|8 / 8|8 / 8|pick up the chocolate pudding and place it in the basket|
|libero_object:9|0 / 0|0 / 0|0 / 0|0 / 0|0 / 0|0 / 0|pick up the orange juice and place it in the basket|
|libero_spatial:0|7 / 7|7 / 6|7 / 7|7 / 7|7 / 7|7 / 7|pick up the black bowl between the plate and the ramekin and place it on the plate|
|libero_spatial:1|8 / 7|8 / 7|8 / 8|6 / 6|8 / 8|8 / 8|pick up the black bowl next to the ramekin and place it on the plate|
|libero_spatial:2|8 / 8|8 / 8|7 / 7|7 / 7|7 / 7|7 / 7|pick up the black bowl from table center and place it on the plate|
|libero_spatial:3|7 / 5|7 / 5|7 / 7|7 / 7|7 / 7|7 / 7|pick up the black bowl on the cookie box and place it on the plate|
|libero_spatial:4|0 / 0|0 / 0|0 / 0|0 / 0|0 / 0|0 / 0|pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate|
|libero_spatial:5|7 / 6|6 / 6|2 / 2|2 / 2|2 / 2|1 / 1|pick up the black bowl on the ramekin and place it on the plate|
|libero_spatial:6|8 / 6|8 / 6|8 / 8|8 / 8|8 / 8|8 / 8|pick up the black bowl next to the cookie box and place it on the plate|
|libero_spatial:7|7 / 7|0 / 0|7 / 7|4 / 4|6 / 6|5 / 5|pick up the black bowl on the stove and place it on the plate|
|libero_spatial:8|7 / 5|7 / 5|7 / 7|7 / 7|7 / 7|7 / 7|pick up the black bowl next to the plate and place it on the plate|
|libero_spatial:9|4 / 4|4 / 4|4 / 4|4 / 4|4 / 4|5 / 5|pick up the black bowl on the wooden cabinet and place it on the plate|
