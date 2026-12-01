# Mọi câu robot có thể nói (G20)

- **Motivation/Background**: Documents the complete deterministic catalog of Vietnamese robot response templates used in Milestone G20.
- **Purpose**: Ensure transparent auditing of safe, non-clinical hospital robot utterances across all intents.
- **Overview Pipeline**: Generated from `responses.py` and `hospital_map.json`.
- **Detailed Plan**: Intent-to-template table covering answer, guide, repeat, refuse, clarify, and emergency actions.
- **References**: [sim_vision/PROGRESS.md](../PROGRESS.md), [nlu_tts_dialogue_prompt.md](../../docs/PROMPT/nlu_tts_dialogue_prompt.md)
- **Created**: 2026-10-22T01:59:32+07:00
- **Last Updated**: 2026-12-01T08:52:00+07:00

---

[STATUS: COMPLETED]

---

Sinh từ `nlu.policy.all_responses()`: 20 intent ✕ slot (mọi khoa, phòng, tiện ích trong `hospital_map.json` giả lập, hoặc không slot) ✕ số lần hỏi lại ✕ độ tin cậy. Cần người dùng duyệt (U5): không có lời khuyên y khoa, không có địa điểm ngoài bản đồ.

Tổng: 83 câu.

1. Dạ, anh chị cần tìm nhà vệ sinh, thang máy hay chỗ gửi xe ạ?
2. Dạ, anh chị cần tôi giúp gì ạ?
3. Dạ, anh chị muốn đến khoa nào ạ?
4. Dạ, anh chị muốn đến phòng nào ạ?
5. Dạ, anh chị nói lại giúp tôi được không ạ?
6. Dạ, bãi gửi xe ở tầng hầm, lối xuống ở cổng chính ạ.
7. Dạ, câu hỏi về chuyên môn y khoa tôi không trả lời được. Anh chị vui lòng hỏi bác sĩ hoặc điều dưỡng nhé.
8. Dạ, căng tin ở dãy nhà phía sau, tầng 1 ạ.
9. Dạ, khoa Cơ xương khớp ở tầng 3, phòng 315. Mời anh chị đi theo tôi.
10. Dạ, khoa Cấp cứu ở tầng 1, phòng 101. Mời anh chị đi theo tôi.
11. Dạ, khoa Da liễu ở tầng 2, phòng 220. Mời anh chị đi theo tôi.
12. Dạ, khoa Hô hấp ở tầng 3, phòng 320. Mời anh chị đi theo tôi.
13. Dạ, khoa Mắt ở tầng 2, phòng 230. Mời anh chị đi theo tôi.
14. Dạ, khoa Nhi ở tầng 4, phòng 401. Mời anh chị đi theo tôi.
15. Dạ, khoa Nội tổng quát ở tầng 1, phòng 120. Mời anh chị đi theo tôi.
16. Dạ, khoa Răng hàm mặt ở tầng 2, phòng 240. Mời anh chị đi theo tôi.
17. Dạ, khoa Sản ở tầng 4, phòng 410. Mời anh chị đi theo tôi.
18. Dạ, khoa Tai mũi họng ở tầng 2, phòng 210. Mời anh chị đi theo tôi.
19. Dạ, khoa Thần kinh ở tầng 3, phòng 330. Mời anh chị đi theo tôi.
20. Dạ, khoa Tim mạch ở tầng 3, phòng 301. Mời anh chị đi theo tôi.
21. Dạ, khoa Tiêu hóa ở tầng 2, phòng 205. Mời anh chị đi theo tôi.
22. Dạ, khoa cấp cứu ở cổng phía đông, tầng 1 ạ.
23. Dạ, khu ghế chờ ở giữa sảnh chính, tầng 1 ạ.
24. Dạ, không có gì ạ. Chúc anh chị mau khỏe.
25. Dạ, mình đi tiếp nhé.
26. Dạ, mời anh chị đi theo tôi đến khoa Cơ xương khớp, tầng 3.
27. Dạ, mời anh chị đi theo tôi đến khoa Cấp cứu, tầng 1.
28. Dạ, mời anh chị đi theo tôi đến khoa Da liễu, tầng 2.
29. Dạ, mời anh chị đi theo tôi đến khoa Hô hấp, tầng 3.
30. Dạ, mời anh chị đi theo tôi đến khoa Mắt, tầng 2.
31. Dạ, mời anh chị đi theo tôi đến khoa Nhi, tầng 4.
32. Dạ, mời anh chị đi theo tôi đến khoa Nội tổng quát, tầng 1.
33. Dạ, mời anh chị đi theo tôi đến khoa Răng hàm mặt, tầng 2.
34. Dạ, mời anh chị đi theo tôi đến khoa Sản, tầng 4.
35. Dạ, mời anh chị đi theo tôi đến khoa Tai mũi họng, tầng 2.
36. Dạ, mời anh chị đi theo tôi đến khoa Thần kinh, tầng 3.
37. Dạ, mời anh chị đi theo tôi đến khoa Tim mạch, tầng 3.
38. Dạ, mời anh chị đi theo tôi đến khoa Tiêu hóa, tầng 2.
39. Dạ, mời anh chị đi theo tôi đến phòng 105, tầng 1.
40. Dạ, mời anh chị đi theo tôi đến phòng 110, tầng 1.
41. Dạ, mời anh chị đi theo tôi đến phòng 112, tầng 1.
42. Dạ, mời anh chị đi theo tôi đến phòng 115, tầng 1.
43. Dạ, mời anh chị đi theo tôi đến phòng 125, tầng 1.
44. Dạ, mời anh chị đi theo tôi đến phòng 130, tầng 1.
45. Dạ, mời anh chị đi theo tôi đến phòng 135, tầng 1.
46. Dạ, mời anh chị đi theo tôi đến phòng 140, tầng 1.
47. Dạ, mời anh chị đi theo tôi đến phòng 205, tầng 2.
48. Dạ, mời anh chị đi theo tôi đến phòng 208, tầng 2.
49. Dạ, mời anh chị đi theo tôi đến phòng 211, tầng 2.
50. Dạ, mời anh chị đi theo tôi đến phòng 302, tầng 3.
51. Dạ, mời anh chị đi theo tôi đến phòng 303, tầng 3.
52. Dạ, mời anh chị đi theo tôi đến phòng 304, tầng 3.
53. Dạ, mời anh chị đi theo tôi đến phòng 310, tầng 3.
54. Dạ, nhà thuốc ở cuối sảnh chính, tầng 1 ạ.
55. Dạ, nhà vệ sinh ở cạnh thang máy, tầng nào cũng có ạ.
56. Dạ, nơi mượn xe lăn ở quầy tiếp đón, tầng 1 ạ.
57. Dạ, phòng 105 ở tầng 1. Mời anh chị đi theo tôi.
58. Dạ, phòng 110 ở tầng 1. Mời anh chị đi theo tôi.
59. Dạ, phòng 112 ở tầng 1. Mời anh chị đi theo tôi.
60. Dạ, phòng 115 ở tầng 1. Mời anh chị đi theo tôi.
61. Dạ, phòng 125 ở tầng 1. Mời anh chị đi theo tôi.
62. Dạ, phòng 130 ở tầng 1. Mời anh chị đi theo tôi.
63. Dạ, phòng 135 ở tầng 1. Mời anh chị đi theo tôi.
64. Dạ, phòng 140 ở tầng 1. Mời anh chị đi theo tôi.
65. Dạ, phòng 205 ở tầng 2. Mời anh chị đi theo tôi.
66. Dạ, phòng 208 ở tầng 2. Mời anh chị đi theo tôi.
67. Dạ, phòng 211 ở tầng 2. Mời anh chị đi theo tôi.
68. Dạ, phòng 302 ở tầng 3. Mời anh chị đi theo tôi.
69. Dạ, phòng 303 ở tầng 3. Mời anh chị đi theo tôi.
70. Dạ, phòng 304 ở tầng 3. Mời anh chị đi theo tôi.
71. Dạ, phòng 310 ở tầng 3. Mời anh chị đi theo tôi.
72. Dạ, quầy bảo hiểm y tế ở cạnh quầy tiếp đón, tầng 1 ạ.
73. Dạ, quầy thu ngân ở bên phải sảnh chính, tầng 1 ạ.
74. Dạ, quầy tiếp đón ở ngay sảnh chính, tầng 1 ạ.
75. Dạ, quầy ưu tiên ở bên trái sảnh chính, tầng 1 ạ.
76. Dạ, thang máy ở giữa hành lang chính, tầng 1 ạ.
77. Dạ, thời gian chờ tùy từng lúc. Anh chị xem bảng gọi số ở khu chờ, hoặc tôi gọi nhân viên giúp nhé.
78. Dạ, tôi dừng lại đây chờ anh chị ạ.
79. Dạ, tôi sẽ nói to hơn ạ.
80. Dạ, tôi sẽ đi chậm lại ạ.
81. Dạ, tôi đang gọi nhân viên đến hỗ trợ anh chị ạ.
82. Tôi sẽ gọi nhân viên hỗ trợ anh chị ạ.
83. Tôi đang gọi nhân viên y tế ngay. Anh chị giữ bình tĩnh nhé.
