# KHẢM design

Version history: v0.1 (owner, 25/12/2026, verbatim below), v0.2 (owner, after X1; summary at the end).

---

KHẢM — kiến trúc AI không transformer, học bằng ghi và ngủ
Dec 25, 2026 · @ClaudeMax
Tóm tắt
KHẢM là một hệ học máy không dùng transformer, không dùng ma trận số thực và không dùng backprop. Trọng số là một tập mảnh nhị phân mọc dần trong một bộ nhớ tra theo nội dung. Học gồm hai pha: thức ghi một lượt, ngủ nén thành trừu tượng. Suy luận là ghép mảnh thành ứng viên rồi chạy thật để kiểm chứng.
Tên KHẢM lấy từ tranh khảm: không có tấm lớn nào, chỉ có rất nhiều mảnh nhỏ ghép lại. Giữa các mảnh có đường: liên kết mạnh lên mỗi lần hai mảnh cùng góp vào một lời giải đúng.
Ba canh bạc của thiết kế:
1.  Dung lượng tách khỏi kích thước lõi. Học thêm là mọc thêm mảnh, không phải phình ma trận. Không có con số “bao nhiêu B”.
2.  Học một ví dụ tốn gần như hằng số. Mỗi đoạn dữ liệu chỉ cần vài phép tra và vài phép ghi bằng XOR và đếm bit, chạy trên CPU.
3.  Khái quát đến từ nén và kiểm chứng. Pha ngủ tìm cấu trúc lặp lại và đặt tên cho nó. Trình thông dịch xác nhận cái gì đúng.
Trạng thái: thiết kế nghiên cứu, chưa được chứng minh. Mục tiêu đầu tiên hẹp và đo được: tổng hợp hàm Python từ mô tả và test, train trong vài giờ trên một laptop.
[widget]
Dữ liệu đi qua bộ mã hóa vào kho mảnh; pha ngủ nén kho thành thư viện; kết quả chạy thật quay về cập nhật kho.
Khía cạnh	Transformer	KHẢM
Đơn vị trọng số	Số thực trong ma trận cố định	Mảnh nhị phân 8.192 bit, số lượng tăng dần
Cách học	Gradient qua toàn mạng, nhiều epoch	Ghi cục bộ một lượt, nén định kỳ
Thêm kiến thức mới	Fine-tune, dễ quên cái cũ	Ghi mảnh mới, mảnh cũ không bị đụng
Phần cứng chính	GPU, phép nhân ma trận	CPU, XOR và popcount
Suy luận	Sinh token tự hồi quy	Ghép mảnh, tìm kiếm, chạy để kiểm
Giải thích được	Khó	Mỗi mảnh có nguồn gốc và lịch sử dùng
Điểm yếu dự kiến	Chi phí train, khó học liên tục	Hiểu ngôn ngữ mơ hồ, nguy cơ chỉ học thuộc
Nguyên lý thiết kế và giới hạn
Mọi quyết định trong KHẢM (thêm mảnh, gộp mảnh, tạo ký hiệu mới, chọn lời giải) đều qua một thước đo chung: độ dài mô tả tối thiểu (MDL). Hệ thống ưu tiên mô hình làm cho mô hình cộng dữ liệu ngắn nhất.
\mathcal{L}_{\text{tổng}} = \mathcal{L}(\text{mô hình}) + \mathcal{L}(\text{dữ liệu} \mid \text{mô hình})
Một mảnh được giữ khi số bit nó tiết kiệm lúc dự đoán lớn hơn số bit cần để lưu nó. Một ký hiệu trừu tượng được tạo khi nó làm thư viện cộng dữ liệu ngắn đi.
Sáu nguyên lý
1.  Tri thức cục bộ. Mỗi điều học được chỉ sửa vài mảnh. Học điều mới không ghi đè điều cũ.
2.  Tính bằng bit. Phép toán lõi là XOR, đa số và dịch vòng. CPU nào cũng chạy nhanh, không cần GPU.
3.  Nén là hiểu. Khái quát hóa được đo bằng mức nén, không bằng cảm giác.
4.  Kiểm chứng thay niềm tin. Cái gì chạy được thì chạy. Kết quả chạy quyết định độ tin của mảnh.
5.  Mọc theo nhu cầu. Cấu trúc chỉ mọc khi hệ thống đoán sai (bất ngờ), và co lại khi thừa.
6.  Mọi thứ có nguồn gốc. Mỗi mảnh nhớ nó đến từ dữ liệu nào hay lần chạy nào, nên sửa sai được.
Bốn giới hạn không né được
• Tri thức phải đến từ đâu đó. Không kiến trúc nào tự tạo ra kiến thức. Nó đến từ dữ liệu hoặc từ việc tương tác với môi trường (chạy code).
• Khái quát tốn tìm kiếm. Tìm cấu trúc nén là bài toán tìm kiếm. Transformer trả chi phí này bằng gradient; KHẢM trả bằng pha ngủ. Pha thức nhanh, nhưng pha ngủ sẽ là nơi ngốn compute.
• Hệ dựa trên ghi nhớ dễ chững lại. Lặp lại cái đã thấy thì giỏi, biến thể mới thì kém. Pha ngủ và lớp thông minh tồn tại để chống đúng điều này.
• Ngôn ngữ người mơ hồ là điểm yếu. Hiểu một yêu cầu viết lỏng lẻo là chỗ mạng neural mạnh nhất. KHẢM để dành một nhánh mọc thêm cho việc này.
Vì những giới hạn trên, KHẢM không hứa ngang frontier. Nó hứa một thứ kiểm chứng được: học nhanh hơn nhiều lần trên CPU, học liên tục không quên, và mỗi câu trả lời truy được nguồn.
Biểu diễn: mảnh và hypervector
Mọi thứ trong KHẢM (ký tự, token, kiểu node AST, ngữ cảnh, chương trình, lỗi) đều là một vector nhị phân D = 8.192 bit, tức 1 KB. Cách làm này dựa trên hyperdimensional computing (HDC).
Vì sao 8.192 bit
Hai vector ngẫu nhiên D bit lệch nhau trung bình D/2 bit, với độ lệch chuẩn √D/2. Với D = 8.192, khoảng cách là 4.096 ± 45 bit. Vậy hai vector cách nhau dưới khoảng 3.800 bit gần như chắc chắn có liên quan thật. Không gian này chứa được số khái niệm gần như vô hạn mà chúng không giẫm lên nhau.
Bốn phép toán
Phép	Ký hiệu	Cài đặt	Ý nghĩa
Gắn kết	a ⊗ b	XOR từng bit	Ghép vai trò với giá trị. Tự đảo ngược: (a ⊗ b) ⊗ b = a
Gộp	⊕(a, b, c…)	Bỏ phiếu đa số từng bit	Tập hợp; kết quả giống mọi thành phần
Hoán vị	ρ(a)	Dịch vòng bit	Mã hóa thứ tự và vị trí
So sánh	sim(a, b)	1 − Hamming(a, b)/D	Độ giống; tính bằng XOR rồi popcount
Vector của ký hiệu gốc được sinh bằng hàm băm có hạt giống cố định. Không cần lưu bảng mã: ai có cùng hạt giống sẽ có cùng vector.
Cấu trúc vai trò–giá trị
Một bản ghi là tổng của các cặp vai trò gắn với giá trị:
R = \oplus_i (\text{vai trò}_i \otimes \text{giá trị}_i)
Muốn hỏi “giá trị của vai trò X là gì” thì tính R ⊗ X. Kết quả gần đúng, nên đưa qua bộ nhớ dọn dẹp: tìm vector sạch gần nhất trong bảng mã. Ví dụ, một hàm Python là TÊN ⊗ h(tên) ⊕ THAM_SỐ ⊗ h(tham số) ⊕ THÂN ⊗ h(thân).
Mã hóa đa tầng
Cùng một đoạn code được nhìn ở năm tầng. Mỗi tầng sinh khóa riêng và có mảnh riêng.
Tầng	Nhìn thấy gì	Cách mã hóa ngữ cảnh
T0 ký tự	8 byte gần nhất	⊗ của ρ^i(byte_i)
T1 token	6–12 token gần nhất	⊗ của ρ^i(token_i), thêm bản bỏ qua token xa
T2 cây AST	Node cha, anh em, vai trò trong cha	node = kiểu ⊗ ρ(⊕ con), đệ quy
T3 luồng dữ liệu	Biến nào định nghĩa ở đâu, dùng ở đâu	⊕ các cặp (biến ⊗ nơi định nghĩa) trong phạm vi
T4 ý định	Docstring, tên hàm, mô tả tiếng người	⊕ các từ có trọng số, kèm cụm 2 từ
Tầng thấp cho độ chính xác cục bộ. Tầng cao cho khả năng nhìn xa mà không cần attention. Sau mỗi vòng ngủ, ký hiệu mới từ thư viện được thêm vào bảng mã, nên các tầng tự “dâng cao” theo thời gian.
Cấu trúc một mảnh
Trường	Kích thước	Nội dung
Khóa	1.024 byte	Vector ngữ cảnh 8.192 bit
Tầng	1 byte	T0 đến T4, hoặc mảnh thư viện
Nội dung	~128 byte	Top-16 ký hiệu tiếp theo kèm số đếm, hoặc con trỏ tới ký hiệu thư viện
Độ tin	8 byte	Số lần đúng và số lần sai khi được dùng
Đường đi ra	~64 byte	Tối đa 8 liên kết tới mảnh khác, mỗi cái có trọng số
Tuổi	8 byte	Lần dùng cuối, số lần dùng
Nguồn	8 byte	Mã của dữ liệu hoặc lần chạy đã sinh ra mảnh
Tổng khoảng 1,25 KB mỗi mảnh. 10 triệu mảnh chiếm khoảng 12,5 GB; 100 triệu mảnh khoảng 125 GB, phải nằm trên SSD. Ước tính, chưa đo.
Bộ nhớ: chỉ mục, phân tầng, vòng đời mảnh
Bộ nhớ là “bộ não” của KHẢM. Nó phải trả về các mảnh gần nhất trong vài micro giây, dù có hàng trăm triệu mảnh.
Ba tầng lưu trữ
Tầng	Nơi	Chứa gì	Truy cập
Nóng	RAM	Chỉ mục, bản rút gọn 1.024 bit của mọi khóa, mảnh hay dùng	Mỗi token
Ấm	SSD NVMe	Mảnh đầy đủ	Khi ứng viên từ chỉ mục cần kiểm lại
Lạnh	Ổ thường hoặc nén	Nhật ký trải nghiệm gốc, bằng chứng, phiên bản cũ	Chỉ trong pha ngủ hoặc khi truy nguồn
Bản rút gọn 1.024 bit lấy cố định một tập con bit của khóa. Nó đủ để lọc ứng viên; khóa đầy đủ chỉ đọc cho vài ứng viên cuối. Với 100 triệu mảnh, phần rút gọn chiếm khoảng 12,8 GB RAM (ước tính).
Chỉ mục tìm gần nhất
• LSH lấy mẫu bit: T = 16 bảng băm, mỗi bảng lấy 24 bit ngẫu nhiên của khóa làm địa chỉ ô. Mảnh gần nhau rơi cùng ô với xác suất cao.
• Dò nhiều ô: mỗi bảng dò thêm các ô lệch 1–2 bit, tăng độ phủ mà không tăng số bảng.
• Kiểm lại bằng popcount: ứng viên được so khoảng cách Hamming thật. Với lệnh VPOPCNTQ (AVX-512), so 8.192 bit cỡ vài chục nano giây (ước tính).
• Mỗi tầng mã hóa một chỉ mục riêng, để tầng T0 đông đúc không lấn át tầng T3 thưa.
Đường giữa các mảnh
Mỗi khi mảnh A được dùng ngay trước mảnh B trong một lời giải đúng, liên kết A → B được cộng thêm trọng số. Liên kết không được dùng sẽ yếu dần theo thời gian. Đây là cơ chế “mọc đường” bên trong mô hình:
• Đường mạnh thành thói quen: suy luận đi theo nó trước, rất nhanh.
• Đường yếu là khả năng: thỉnh thoảng được thử để khám phá.
• Chuỗi đường hay đi cùng nhau là ứng viên để pha ngủ đóng gói thành một ký hiệu thư viện.
Vòng đời một mảnh
1.  Sinh: tạo ra khi hệ thống đoán sai mà không có mảnh đủ gần.
2.  Thử việc: được dùng nhưng có trọng số thấp; chưa được phép lan đường.
3.  Đã kiểm: đạt đủ số lần đúng, hoặc tham gia một lời giải pass test.
4.  Hợp nhất: pha ngủ gộp nó với các mảnh giống vào một mảnh mẫu. Mảnh gốc chỉ giữ lại nếu nó là ngoại lệ.
5.  Lưu trữ hoặc xóa: mảnh không trả nổi chi phí lưu của nó (theo MDL) bị chuyển xuống tầng lạnh rồi xóa. Bằng chứng gốc luôn được giữ để kiểm tra lại.
Pha thức: ghi một lượt
Pha thức đọc dữ liệu đúng một lần và chỉ ghi khi hệ thống đoán sai. Đây là nguồn của tốc độ train: không gradient, không nhiều epoch, chi phí mỗi token gần như cố định.
Các bước cho mỗi vị trí t
1.  Mã hóa: sinh khóa ngữ cảnh k_L cho từng tầng L = T0…T4.
2.  Tra: lấy m = 8 mảnh gần nhất mỗi tầng, kèm khoảng cách.
3.  Đoán: trộn nội dung các mảnh thành phân phối p(ký hiệu tiếp theo). Trọng số của mỗi mảnh = độ giống × độ tin.
4.  Đo bất ngờ: s = −log₂ p(ký hiệu thật). Đây là số bit hệ thống “trả” cho vị trí này.
5.  Cập nhật theo ba trường hợp dưới đây.
6.  Nối đường: tăng trọng số liên kết từ mảnh thắng ở bước t−1 tới mảnh thắng ở bước t.
7.  Ghi nhật ký: lưu (vị trí, s, mảnh đã dùng) vào nhật ký tầng lạnh để pha ngủ phát lại.
Ba trường hợp cập nhật
Trường hợp	Điều kiện	Hành động
Đoán đúng, tự tin	s < τ_thấp	Chỉ tăng độ tin của mảnh đã dùng. Không ghi gì mới
Có mảnh gần	Khoảng cách < θ_gần	Cộng số đếm ký hiệu thật vào mảnh đó, theo tỉ lệ độ giống (kiểu Hebbian)
Bất ngờ, không có mảnh gần	s > τ_cao và khoảng cách ≥ θ_gần	Sinh mảnh mới: khóa = ngữ cảnh, nội dung = ký hiệu thật, trạng thái thử việc
Ghi theo bất ngờ là điều giữ cho bộ nhớ không nổ. Phần lớn token trong code là dễ đoán (dấu ngoặc, từ khóa), nên phần lớn vị trí không sinh mảnh mới.
Trộn các tầng mà không cần gradient
Mỗi tầng là một “chuyên gia”. Trọng số tin cậy w_L của tầng được cập nhật bằng luật nhân (Hedge) theo số bit nó tốn:
w_L \leftarrow w_L \cdot 2^{-\eta \, s_L}, \qquad p = \frac{\sum_L w_L \, p_L}{\sum_L w_L}
Tầng đoán tốt trong ngữ cảnh hiện tại sẽ tự được nghe nhiều hơn. Trọng số được giữ riêng theo loại ngữ cảnh (trong chuỗi, trong biểu thức, đầu hàm…), nên hệ thống học được “khi nào tin tầng nào”.
Chi phí ước tính
Mỗi token: 5 tầng × (mã hóa + 16 lần dò bảng + khoảng 50 phép so popcount). Ước tính 2–10 micro giây mỗi token trên một nhân CPU hiện đại. Với 16 nhân, 300 triệu token (khoảng 1 GB code) mất khoảng 1–3 phút cho pha thức (chưa tính pha ngủ). Đây là con số phải đo ở thí nghiệm X1, không phải kết quả.
So sánh: train một transformer nhỏ trên cùng dữ liệu thường cần GPU và nhiều epoch. Nhưng so sánh công bằng phải theo chất lượng đạt được trên cùng thời gian, không chỉ tốc độ.
Pha ngủ: nén thành trừu tượng
Pha ngủ biến một kho mảnh học thuộc thành một hệ thống hiểu. Nó gộp mảnh giống nhau, xóa mảnh thừa, và tìm cấu trúc lặp lại để đặt tên thành ký hiệu mới. Ý tưởng lấy từ DreamCoder, nơi thư viện ký hiệu và chiến lược tìm kiếm nâng nhau lên qua các vòng thức–ngủ (DreamCoder, PLDI 2021).
Pha ngủ chạy khi số mảnh nóng vượt ngưỡng, hoặc sau mỗi N triệu token. Dự kiến nó chiếm phần lớn compute: tỉ lệ thời gian thức : ngủ khoảng 1 : 3 (giả định, cần đo).
Bảy bước của một giấc ngủ
1.  Phát lại. Lấy mẫu các đoạn trong nhật ký, ưu tiên đoạn bất ngờ cao và lời giải thất bại.
2.  Gộp. Gom các mảnh cách nhau dưới θ_gộp và có nội dung tương thích. Mảnh mẫu mới có khóa = ⊕ các khóa, nội dung = tổng số đếm. Mảnh nào có nội dung lệch xa (KL > δ) được giữ lại làm ngoại lệ.
3.  Tỉa. Phát lại nhật ký với và không có mỗi mảnh. Mảnh nào tiết kiệm ít bit hơn chi phí lưu nó thì chuyển xuống tầng lạnh.
4.  Trừu tượng hóa. Tìm các cây con AST và chuỗi đường hay lặp trong lời giải đã kiểm. Dùng phản hợp nhất (anti-unification): giữ phần chung, thay phần khác nhau bằng lỗ. Kết quả là một ký hiệu mới λ có tham số.
5.  Mã hóa lại. Viết lại nhật ký bằng ký hiệu mới. Ngữ cảnh ngắn đi, nên tầng trên nhìn được xa hơn.
6.  Mơ. Ghép ngẫu nhiên các ký hiệu thư viện thành chương trình, chạy để lấy cặp vào–ra. Mỗi cặp là một bài tập tổng hợp có đáp án chắc chắn đúng, dùng để dạy chiến lược tìm kiếm.
7.  Củng cố đường. Đường hay dẫn tới lời giải đúng được tăng; đường lâu không dùng bị giảm theo đường cong quên.
Khi nào một ký hiệu mới được chấp nhận
Ký hiệu λ được giữ khi nó làm tổng độ dài mô tả giảm:
\Delta \mathcal{L} = \mathcal{L}(\lambda) - \sum_{\text{lần dùng}} \big( \mathcal{L}(\text{bản khai triển}) - \mathcal{L}(\text{lời gọi } \lambda) \big) < 0
Ví dụ: nếu mẫu “duyệt list, lọc theo điều kiện, gom kết quả” xuất hiện 4.000 lần, gói nó thành filter_collect(xs, cond) tiết kiệm nhiều bit hơn chi phí định nghĩa. Lần sau, hệ thống tìm kiếm trên filter_collect như một bước duy nhất, không phải ghép lại từ 15 token.
Vì sao đây là nơi trí thông minh mọc ra
• Tầng khái niệm tự hình thành. Ký hiệu mới được dùng để tạo ký hiệu cao hơn ở giấc ngủ sau. Sau nhiều vòng, hệ thống có hệ phân cấp khái niệm mà không ai thiết kế tay.
• Không gian tìm kiếm co lại. Chương trình dài 50 token có thể chỉ còn 5 bước gọi thư viện. Tìm kiếm khó theo cấp số mũ với độ dài, nên rút ngắn là lợi rất lớn.
• Khái quát có kiểm soát. Một ký hiệu chỉ được chấp nhận nếu nó vừa nén được, vừa không làm hỏng lời giải đã kiểm. Bằng chứng gốc vẫn được giữ, nên quy luật sai có thể bị phát hiện và rút lại.
Giới hạn của pha ngủ
Phản hợp nhất trên hàng triệu cây là bài toán tổ hợp. Cần giới hạn: chỉ xét cây con có tần suất trên ngưỡng, giới hạn số lỗ (≤ 3), và dùng băm cấu trúc để gom ứng viên trước. Nếu pha ngủ không theo kịp tốc độ dữ liệu, đây sẽ là nút thắt chính của cả hệ thống.
Suy luận: vòng suy nghĩ hai hệ
KHẢM không sinh câu trả lời một mạch từ trái sang phải rồi thôi. Nó có hai hệ: một hệ nhanh đi theo đường quen, một hệ chậm tìm kiếm và kiểm chứng. Bộ siêu nhận thức quyết định khi nào chuyển từ hệ nhanh sang hệ chậm.
Hệ 1: đi đường quen
• Mã hóa yêu cầu ở tầng T4 (ý định), tra mảnh và ký hiệu thư viện gần nhất.
• Đi theo các đường mạnh nhất để dựng một bản nháp trong một lượt.
• Trả về ngay nếu độ tin cao và nháp pass test có sẵn. Phần lớn câu hỏi quen thuộc dừng ở đây, tốn vài mili giây.
Hệ 2: tìm kiếm có kiểm chứng
Khi độ tin thấp hoặc nháp fail, hệ 2 chạy vòng sau trong một ngân sách thời gian:
1.  Phân rã: tách yêu cầu thành mục tiêu con, dùng mảnh kế hoạch (được học từ các lời giải cũ có cấu trúc tương tự).
2.  Sinh ứng viên: ghép ký hiệu thư viện cho từng mục tiêu con. Thứ tự thử theo điểm ưu tiên bên dưới.
3.  Mô phỏng trước: dùng mảnh dự đoán kết quả để loại nhanh ứng viên chắc chắn sai mà không cần chạy.
4.  Chạy thật: chạy ứng viên còn lại trong sandbox với test.
5.  Sửa: nếu fail, mã hóa thông báo lỗi và dòng lỗi thành khóa, tra bộ nhớ trải nghiệm tìm cách sửa đã từng thành công với lỗi tương tự.
6.  Lặp cho đến khi pass, hết ngân sách, hoặc siêu nhận thức quyết định dừng và hỏi lại người dùng.
Điểm ưu tiên của một ứng viên
\text{điểm}(c) = \log P_{\text{đường}}(c) + \alpha \cdot \text{sim}(c, \text{yêu cầu}) + \beta \cdot \overline{\text{độ tin}}(c) - \gamma \cdot \mathcal{L}(c)
• P_đường: xác suất theo trọng số các đường mà ứng viên đi qua.
• sim: ứng viên khớp ý định đến đâu.
• Độ tin trung bình: các mảnh dùng trong ứng viên đáng tin đến đâu.
• L(c): độ dài mô tả. Chương trình ngắn hơn được thử trước (dao cạo Occam).
Các hệ số α, β, γ không học bằng gradient. Chúng được chỉnh bằng thuật toán bandit trên bộ bài kiểm tra (xem phần lớp thông minh).
Thuật toán tìm kiếm
• Mặc định: tìm kiếm ưu tiên tốt nhất với beam rộng 32, theo điểm trên.
• Bài nhiều bước: MCTS, lấy kết quả chạy test (tỉ lệ test pass) làm giá trị nút.
• Song song: các nhánh tìm kiếm độc lập chạy trên nhiều nhân CPU, chia sẻ một bảng “đã thử” để không trùng.
Trả lời bằng ngôn ngữ người
Giải thích bằng lời được ghép từ mảnh giải thích gắn với ký hiệu thư viện đã dùng, kèm nguồn. Cách này chắc chắn nhưng cứng. Lời văn tự nhiên là việc của nhánh mọc thêm A.
Lớp thông minh
Lớp này biến một hệ nhớ–ghép–kiểm thành một hệ biết mình đang làm gì. Nó gồm tám cơ chế. Tất cả đều chạy bằng đếm, so sánh và đại số vector, không cần gradient.
1. Siêu nhận thức: biết mình không biết
Mỗi câu trả lời có một độ tin đã hiệu chỉnh, tính từ bốn tín hiệu:
• Khoảng cách tới mảnh gần nhất: xa nghĩa là vùng chưa từng thấy.
• Mức đồng thuận giữa các tầng: các tầng đoán khác nhau nghĩa là mơ hồ.
• Độ tin trung bình của mảnh đã dùng.
• Kết quả kiểm chứng, nếu có.
Điểm thô được đổi thành xác suất bằng cách chia ngăn trên bộ kiểm tra riêng (hồi quy đơn điệu, chỉ cần đếm). Theo độ tin, hệ thống chọn một trong bốn hành động: trả lời, trả lời kèm cảnh báo, đi tra tài liệu, hoặc hỏi lại người dùng. Nói “tui không chắc” đúng lúc là một dạng thông minh.
2. Loại suy bằng đại số gắn kết
Vì phép XOR tự đảo ngược, một ánh xạ giữa hai cấu trúc có thể được tính ra và áp dụng cho cấu trúc thứ ba:
M = A \otimes B, \qquad D \approx \text{dọn dẹp}(C \otimes M)
Ví dụ: A = cách duyệt list trong Python, B = cách duyệt Vec trong Rust. Áp M lên C = cách lọc list trong Python, hệ thống đoán được D = cách lọc Vec trong Rust, rồi kiểm bằng trình biên dịch. Đây là cách chuyển kiến thức sang miền mới mà không cần dữ liệu mới. Để tách một vector gộp ngược thành các thành phần, dùng mạng cộng hưởng (resonator network).
3. Tò mò: tự chọn bài vừa sức
Phần thưởng nội tại = tiến bộ học: mức giảm bất ngờ trung bình của một vùng bài sau khi luyện. Vùng quá dễ (bất ngờ đã thấp) và quá khó (không giảm được) đều cho thưởng thấp. Hệ thống dồn thời gian vào vùng đang tiến bộ nhanh nhất.
4. Mô phỏng trước khi làm
Mảnh kết quả học “chạy đoạn này với đầu vào này thì ra gì”. Trước khi chạy thật, hệ thống đoán kết quả. Đoán sai là tín hiệu học mạnh nhất, vì nó chỉ đúng chỗ mô hình về code còn sai. Dần dần hệ thống có một mô hình thế giới về cách code chạy.
5. Tự kiểm nghiêm ngặt
• Tự sinh test từ mô tả, kèm kiểm thử theo thuộc tính (property-based).
• Kiểm thử đột biến: cố ý làm hỏng lời giải. Nếu test vẫn pass thì bộ test quá yếu, phải sinh thêm.
• Chỉ lời giải vượt cả hai mới được ghi là “đã kiểm”.
6. Hội đồng nội bộ
Chạy k = 3 bộ mã với hạt giống ngẫu nhiên khác nhau, cùng học trên một dữ liệu. Chúng mắc lỗi va chạm băm ở những chỗ khác nhau. Ba bên bất đồng nghĩa là không chắc; đồng thuận thì tin hơn.
7. Khám phá đường mới
Với xác suất nhỏ ε (giảm dần theo mức tự tin), hệ 2 thử một đường yếu thay vì đường mạnh. Đây là cách hệ thống thoát khỏi thói quen sai và tìm lối giải hay hơn.
8. Tự chỉnh tham số không dùng gradient
Các ngưỡng (θ, τ), hệ số điểm (α, β, γ) và tỉ lệ thức : ngủ được chỉnh bằng chiến lược tiến hóa: sinh vài biến thể, chạy trên bộ bài kiểm tra, giữ biến thể tốt nhất. Với chục tham số thì cách này đủ dùng và rẻ.
Công cụ trong vòng học và tự sinh giáo trình
Trình thông dịch là giáo viên không bao giờ mệt của KHẢM. Vì code chạy được, hệ thống tự tạo được lượng bài có đáp án đúng gần như vô hạn, không cần người gán nhãn.
Bộ công cụ
Công cụ	Vai trò	Tín hiệu trả về
Sandbox Python (tiến trình riêng, giới hạn CPU/RAM/mạng)	Chạy ứng viên	Kết quả, ngoại lệ, traceback
Trình chạy test (pytest)	Chấm đúng sai	Tỉ lệ test pass, test nào fail
Kiểm kiểu (mypy) và linter	Bắt lỗi không cần chạy	Loại lỗi, vị trí
Tree-sitter	Tách AST cho tầng T2, T3	Cây cú pháp
Chỉ mục tài liệu	Tra API khi độ tin thấp	Đoạn tài liệu, chữ ký hàm
Mọi tín hiệu trả về đều được mã hóa thành vector, giống dữ liệu thường. Nhờ vậy cặp “lỗi này → cách sửa này” trở thành mảnh trải nghiệm, tra được lần sau.
Chia công và đổ lỗi không cần gradient
Mỗi lời giải để lại một vết dùng: danh sách các mảnh và đường đã tham gia, kèm vị trí trong code.
• Pass: cộng độ tin cho mọi mảnh trong vết, giảm dần theo khoảng cách tới cuối lời giải.
• Fail: dùng dòng lỗi trong traceback để đổ lỗi nặng nhất cho mảnh đã sinh ra dòng đó, nhẹ hơn cho mảnh xung quanh.
• Mảnh bị đổ lỗi nhiều lần quay về trạng thái thử việc, và pha ngủ kế tiếp xem xét lại nó.
Giáo trình bốn bậc
1.  Biểu thức: tính toán một dòng, thao tác chuỗi và list.
2.  Hàm đơn: mô tả + vài cặp vào–ra, kiểu MBPP.
3.  Nhiều hàm: lớp, module nhỏ, hàm gọi nhau.
4.  Kho code: sửa lỗi trong repo có test, kiểu SWE-bench thu nhỏ.
Mỗi bậc chỉ mở khi bậc trước đạt ngưỡng pass. Cơ chế tò mò quyết định trong mỗi bậc nên luyện loại bài nào.
Ba nguồn bài tự sinh
• Cài lỗi rồi sửa. Lấy code đúng có test, cài một đột biến (đổi toán tử, lệch chỉ số một đơn vị, xóa điều kiện). Test fail, hệ thống phải sửa. Đáp án biết trước, nên chấm tự động.
• Mơ. Chương trình ghép ngẫu nhiên từ thư viện, chạy lấy vào–ra, rồi đố hệ thống tìm lại chương trình từ vào–ra.
• Ví dụ trong tài liệu. Đoạn code mẫu trong docs và bộ dữ liệu mở có license phù hợp.
An toàn sandbox
Code do hệ thống tự sinh có thể làm bậy (xóa file, vòng lặp vô tận, gọi mạng). Mọi lần chạy phải nằm trong container không có mạng, hệ thống file chỉ đọc, giới hạn thời gian và bộ nhớ. Đây là yêu cầu bắt buộc ngay từ prototype đầu.
Các đường mọc thêm
Lõi KHẢM (mảnh, thức–ngủ, kiểm chứng) được thiết kế để mọc thêm nhánh mà không phải xây lại. Mỗi nhánh là một loại tầng mã hóa mới, một loại công cụ mới, hoặc một cách chia sẻ mảnh mới. Nhánh chỉ mở khi lõi đã qua điều kiện của nó.
Nhánh	Thêm khả năng	Gắn vào lõi bằng	Mở khi	Rủi ro chính
A. Ngôn ngữ người	Hiểu và viết tiếng Việt, tiếng Anh tự nhiên hơn	Tầng T4 sâu hơn (cụm từ, câu, đoạn); đường nối mảnh ý định với mảnh code	X3 đạt	Đây là chỗ khó nhất; có thể cần nhánh E
B. Nhiều ngôn ngữ lập trình	JavaScript, Rust, Go, SQL	Bảng mã vai trò AST dùng chung; loại suy để chuyển mẫu	X6 đạt	Khác biệt ngữ nghĩa ngầm (ownership trong Rust)
C. Phần cứng chuyên dụng	Nhanh và tiết kiệm điện hơn hàng chục lần	XOR và popcount trên FPGA, hoặc tính toán ngay trong bộ nhớ	Lõi ổn định, có số đo	Chi phí phát triển phần cứng
D. Chia sẻ mảnh	Nhiều máy học riêng rồi gộp; “gói mảnh” cho từng thư viện (ví dụ gói Django)	Mảnh tự chứa, cùng hạt giống mã; gộp bằng pha ngủ theo MDL	X4 đạt	Mảnh độc hại từ nguồn không tin cậy
E. Cầu nối neural nhỏ	Bộ mã hóa ngôn ngữ mơ hồ, không phải transformer	Mạng nhỏ train cục bộ kiểu NoProp, xuất ra vector nhị phân cho tầng T4	Nhánh A kẹt	Phá tính “không gradient” của hệ
F. Kiểm chứng hình thức	Chứng minh code đúng, không chỉ pass test	Thêm công cụ SMT hoặc Lean; mảnh “đã chứng minh” có độ tin cao nhất	X3 đạt	Đặc tả hình thức khó viết
G. Đa phương thức	Đọc ảnh chụp giao diện, sơ đồ	Mã hóa ảnh theo ô lưới: vị trí ⊗ đặc trưng ô	Nhánh A đạt	Đặc trưng ảnh khó làm tốt không cần học sâu
H. Trợ lý dài hạn	Nhớ từng dự án, phong cách code riêng của người dùng	Kho mảnh riêng theo dự án, đặt trên kho chung	X4 đạt	Riêng tư, rò dữ liệu giữa dự án
I. Tự cải tiến kiến trúc	Hệ tự đề xuất tầng mã hóa mới và giữ cái làm giảm MDL	Vòng tiến hóa trên cấu hình tầng	Các nhánh khác ổn định	Tối ưu quá khớp với bộ kiểm tra
Thứ tự đề xuất
• Gần: B và F. Cả hai dùng lại cơ chế có sẵn (loại suy, kiểm chứng) và có cách đo rõ.
• Vừa: A, D, H. Đây là nơi KHẢM trở thành trợ lý dùng được hằng ngày.
• Xa: C, E, G, I. Cần lõi đã chứng minh giá trị trước khi đầu tư.
Nhánh E là lối thoát có chủ đích. Nếu ngôn ngữ người không thể làm tốt bằng HDC thuần, một bộ mã hóa nhỏ học được là cái giá chấp nhận được, miễn là lõi học và suy luận vẫn là KHẢM.
Đánh giá và thí nghiệm
Mỗi thí nghiệm trả lời một câu hỏi và có điều kiện dừng viết sẵn. Nếu một thí nghiệm trượt, phải sửa hoặc bỏ phần thiết kế tương ứng trước khi đi tiếp. Các ngưỡng dưới đây là đề xuất ban đầu, có thể chỉnh sau E0.
Mã	Câu hỏi	Thiết lập	Thước đo	Đi tiếp nếu	Dừng hoặc sửa nếu
E0	Vector 8.192 bit chứa được bao nhiêu?	Gộp k mục, đo tỉ lệ truy xuất đúng; đo tốc độ chỉ mục	Độ chính xác theo k; micro giây mỗi lần tra	Tra 1 triệu mảnh dưới 10 µs	Chậm hơn 100 µs: đổi chỉ mục
X1	Pha thức có học nhanh và đủ tốt không?	1 GB code Python, CPU; so với nanoGPT cùng dữ liệu, cùng thời gian	Độ chính xác đoán token tiếp, bit mỗi token, thời gian train, RAM	Ngang nanoGPT ở cùng thời gian	Kém xa: sửa mã hóa tầng
X2	Pha ngủ có tạo ra khái quát thật không?	Bật pha ngủ; đo trên code của repo chưa từng thấy	Độ dài mô tả; bit mỗi token trên dữ liệu mới	Cả hai cùng giảm	Nén được mà không khái quát: ý tưởng cốt lõi sai
X3	Có viết được hàm đúng không?	Bài kiểu MBPP và LiveCodeBench dễ; có trình thông dịch	pass@1, pass@10, thời gian mỗi bài	Hơn model neural nhỏ cùng ngân sách compute	Thua rõ: xem lại hệ 2
X4	Học thêm có quên cái cũ không?	Dạy API một thư viện mới ra sau dữ liệu gốc	Điểm bài mới; điểm bài cũ trước và sau	Bài cũ giảm dưới 1 điểm	Giảm nhiều: xem lại luật gộp
X5	Hệ có biết mình không biết không?	Trộn bài trong và ngoài vùng đã học	Sai số hiệu chỉnh (ECE); độ chính xác khi được phép từ chối	ECE dưới 0,05	Cao: thêm tín hiệu độ tin
X6	Loại suy có chuyển được kiến thức không?	Học Python, cho ít ví dụ JavaScript	Điểm JavaScript theo số ví dụ	Hơn học JavaScript từ đầu	Không hơn: bỏ cơ chế loại suy
Đối chứng
KHẢM phải thắng đối thủ gần nhất của nó, không chỉ thắng một baseline yếu:
• Mô hình đếm n-gram và kNN-LM: cùng là hệ nhớ. Nếu KHẢM không hơn chúng, phần HDC và pha ngủ không đáng giá.
• Transformer nhỏ cùng thời gian train: đây là đối thủ chính.
• DreamCoder: đối thủ cho phần tổng hợp chương trình.
Quy tắc đánh giá
• Không bao giờ train trên bộ đánh giá. HumanEval và MBPP đã lộ trên mạng nhiều năm, nên ưu tiên LiveCodeBench và bài tự viết mới.
• Luôn báo cáo thời gian, RAM, điện năng và số mảnh, cạnh độ chính xác.
• So sánh theo cùng ngân sách thời gian, tính cả pha ngủ.
Lộ trình, phần cứng, công nghệ
Lộ trình gồm năm giai đoạn trong khoảng 8 tháng cho một người làm toàn thời gian. Mỗi giai đoạn kết thúc bằng một cửa kiểm tra là thí nghiệm ở phần trên. Thời lượng là ước tính.
Phần cứng
Giai đoạn	Máy	Ghi chú
Prototype (P0–P1)	Laptop 16–32 GB RAM, SSD NVMe, CPU có AVX2 hoặc ARM NEON	Không cần GPU
Mở rộng (P2–P4)	Máy trạm 128–256 GB RAM, 32+ nhân, 2–4 TB NVMe	CPU có AVX-512 VPOPCNTQ thì tốt nhất
Baseline đối chứng	1 GPU thuê theo giờ	Chỉ để train transformer nhỏ so sánh
Chi phí chính là thời gian người làm, không phải compute. Toàn bộ lộ trình chạy được trên một máy trạm cá nhân.
Công nghệ
• Lõi: Rust (hoặc C++) cho phép toán bit SIMD, chỉ mục LSH và kho mảnh.
• Giao diện: Python qua PyO3, để viết thí nghiệm nhanh.
• Kho mảnh: LMDB hoặc RocksDB trên SSD; tệp ánh xạ bộ nhớ (mmap) cho tầng nóng.
• Phân tích code: tree-sitter.
• Sandbox: container không mạng (Docker hoặc nsjail), giới hạn CPU, RAM, thời gian.
• Theo dõi thí nghiệm: ghi mọi lần chạy kèm cấu hình và hạt giống, để tái lập được.
Các giai đoạn
Giai đoạn	Thời gian	Làm gì	Cửa kiểm tra
P0 Nền móng	Tuần 1–2	Thư viện HDC, chỉ mục, kho mảnh	E0
P1 Pha thức	Tuần 3–6	Mã hóa 5 tầng, ghi theo bất ngờ, trộn Hedge	X1
P2 Pha ngủ	Tháng 2–3	Gộp, tỉa, phản hợp nhất, mã hóa lại	X2
P3 Vòng công cụ	Tháng 3–5	Sandbox, hệ 2, cài lỗi rồi sửa, mơ	X3, X4
P4 Lớp thông minh	Tháng 5–8	Siêu nhận thức, loại suy, tò mò; mở nhánh B và F	X5, X6
Rủi ro và câu hỏi mở
Rủi ro lớn nhất là KHẢM chỉ học thuộc giỏi mà không khái quát được. X1 và X2 được đặt sớm để phát hiện điều này trước khi tốn nhiều công.
Rủi ro	Dấu hiệu sớm	Cách giảm
Chững ở mức học thuộc	Bit mỗi token trên dữ liệu mới không giảm dù thêm dữ liệu	Đầu tư vào pha ngủ và tầng T2, T3; nếu vẫn chững thì dừng
Bộ nhớ nổ	Số mảnh tăng tuyến tính theo token	Nâng ngưỡng bất ngờ, tỉa mạnh tay hơn
Pha ngủ nổ tổ hợp	Thời gian ngủ tăng nhanh hơn dữ liệu	Giới hạn số lỗ, lọc tần suất, băm cấu trúc
Nhiễu chéo giữa vector	Truy xuất sai khi gộp nhiều mục	Tăng D, giảm số mục mỗi lần gộp, dùng hội đồng 3 hạt giống
Yếu ngôn ngữ người	Hiểu sai yêu cầu dù code đúng	Hỏi lại khi độ tin thấp; nhánh A, rồi nhánh E
Quy luật sai lan rộng	Nhiều lời giải fail cùng dùng một ký hiệu	Truy nguồn, rút ký hiệu, kiểm lại bằng chứng gốc
Đánh giá bị nhiễm	Điểm cao bất thường trên bộ cũ	Dùng bài mới, kiểm trùng lặp dữ liệu train
Sandbox bị vượt	Tiến trình chạm file hoặc mạng	Container không mạng, chỉ đọc, giới hạn cứng
Câu hỏi mở
1.  Một vector 8.192 bit gộp được bao nhiêu mục trước khi truy xuất sai? Cần đo ở E0, không đoán.
2.  Tầng nào góp nhiều nhất vào khái quát: cây AST hay luồng dữ liệu?
3.  Tỉ lệ thức : ngủ tối ưu là bao nhiêu, và nó có đổi theo lượng dữ liệu không?
4.  Ký hiệu thư viện có tiếp tục xếp tầng sâu hơn sau nhiều vòng ngủ, hay dừng lại ở 2–3 tầng?
5.  Loại suy bằng XOR có đủ mạnh với cấu trúc lồng sâu như code thật không?
6.  Ở quy mô nào thì KHẢM hết lợi thế tốc độ so với transformer, nếu tính cả pha ngủ?
Phụ lục
A. Pseudocode lõi
D = 8192  # số bit mỗi vector

def wake(stream, mem, levels, hedge):
    prev = {}
    for t, sym in enumerate(stream):
        keys = {L: L.encode(stream, t) for L in levels}
        hits = {L: mem.nearest(L, keys[L], m=8) for L in levels}
        p_L  = {L: mix(hits[L]) for L in levels}          # độ giống × độ tin
        p    = hedge.combine(p_L, ctx=context_type(stream, t))
        s    = -log2(p[sym])                               # bất ngờ
        hedge.update(p_L, sym, ctx=context_type(stream, t))
        for L in levels:
            best = hits[L][0] if hits[L] else None
            if s < TAU_LOW and best:
                best.reward(sym)                           # chỉ tăng độ tin
            elif best and best.dist < THETA_NEAR:
                best.add_count(sym, w=best.sim)            # Hebbian
            elif s > TAU_HIGH:
                best = mem.new_tile(L, keys[L], sym, state="probation")
            if best and L in prev:
                mem.link(prev[L], best)                    # nối đường
            prev[L] = best
        mem.log(t, s, hits)

def sleep(mem, library, sandbox):
    batch = mem.replay(prioritize="surprise_and_failure")
    mem.merge(theta=THETA_MERGE, kl=DELTA)
    mem.prune(by="mdl", evidence=batch)
    for cand in library.anti_unify(mem.verified_traces(), max_holes=3):
        if library.delta_mdl(cand, batch) < 0:
            library.add(cand)
    mem.reencode(library)
    for prog in library.dream(n=N_DREAMS):
        io = sandbox.run(prog)
        if io.ok:
            mem.write_task(io.examples, prog)
    mem.consolidate_paths(decay=PATH_DECAY)

def solve(task, mem, library, sandbox, budget):
    draft = system1(task, mem)
    if confident(draft) and sandbox.passes(draft, task.tests):
        return draft
    return system2(task, mem, library, sandbox, budget)   # tìm kiếm + sửa
B. Tham số mặc định
Tham số	Giá trị ban đầu	Ý nghĩa
D	8.192 bit	Độ dài vector
m	8	Số mảnh gần nhất mỗi tầng
T	16 bảng × 24 bit	Cấu hình LSH
θ_gần	3.500 bit Hamming	Dưới mức này là “đủ gần” để cộng vào mảnh cũ
θ_gộp	2.500 bit Hamming	Dưới mức này pha ngủ xét gộp
τ_thấp / τ_cao	1 bit / 6 bit	Ngưỡng bất ngờ
δ	0,5 bit KL	Lệch bao nhiêu thì giữ làm ngoại lệ
η	0,1	Tốc độ cập nhật Hedge
Số lỗ tối đa	3	Trong phản hợp nhất
Beam	32	Bề rộng tìm kiếm hệ 2
k hội đồng	3	Số bộ mã hạt giống khác nhau
ε khám phá	0,05, giảm dần	Xác suất thử đường yếu
Mọi giá trị trên là điểm bắt đầu, sẽ được chỉnh bằng E0 và chiến lược tiến hóa.
C. Thuật ngữ
Thuật ngữ	Nghĩa trong KHẢM
Mảnh (tile)	Đơn vị trọng số: khóa nhị phân + nội dung + độ tin + đường + nguồn
Đường	Liên kết có trọng số giữa hai mảnh hay được dùng liền nhau
Bất ngờ	Số bit hệ thống tốn để mã hóa điều thật sự xảy ra
Pha thức	Đọc dữ liệu một lượt, ghi khi bất ngờ
Pha ngủ	Gộp, tỉa, trừu tượng hóa, mơ
Ký hiệu thư viện	Mẫu có tham số do pha ngủ tạo ra, dùng như một bước
Phản hợp nhất	Tìm khuôn chung nhất của nhiều cây, thay phần khác bằng lỗ
MDL	Độ dài mô tả tối thiểu: thước đo chung cho mọi quyết định
Hệ 1 / Hệ 2	Suy luận nhanh theo đường quen / tìm kiếm có kiểm chứng
Dọn dẹp	Tìm vector sạch gần nhất cho một vector nhiễu
D. Tham khảo
• DreamCoder: bootstrapping inductive program synthesis with wake-sleep library learning (PLDI 2021) và bản arXiv: thư viện ký hiệu và vòng thức–ngủ.
• Hyperdimensional Computing, MPCR Lab: XOR, bỏ phiếu đa số, hoán vị trên vector nhị phân.
• Laplace-HDC: Understanding the Geometry of Binary Hyperdimensional Computing (JAIR 2025): hình học của HDC nhị phân.
• hdc-lm, prototype mô hình ngôn ngữ HDC: ghi chú về việc sign() chặn gradient.
• NoProp: Training Neural Networks without Full Back-propagation or Full Forward-propagation: học cục bộ cho nhánh E.
• Conditional Memory via Scalable Lookup (Engram, DeepSeek): bảng tra lớn đặt ngoài GPU với chi phí thấp.
• Memory Layers at Scale (Meta): bộ nhớ key–value thưa thay lớp FFN.
• Theo trí nhớ, chưa mở trang: Frady và cộng sự, Resonator Networks (Neural Computation, 2020); Kanerva, What We Mean When We Say “What’s the Dollar of Mexico?” (2010).

---

## v0.2 (owner, 25/12/2026, after X1 failed)

Main conclusion: at the token level exact counting is the best thing there is. HDC can only help where counting
cannot: smoothing for contexts never seen. KHẢM should use n-gram counting as its core and HDC only as a
fallback when the n-gram model has to back off to a low order.

| Part | v0.1 (failed) | v0.2 |
|---|---|---|
| T0–T1 | HDC tiles, XOR keys | exact n-gram counts, orders 1–6, Kneser-Ney or PPM smoothing, always written |
| T2–T4 | XOR keys | weighted bundle keys: nearer tokens get more votes in the majority |
| When HDC is used | every position | only when the n-gram backs off to order ≤ 2 |
| Index | 16 tables × 24 bits, θ = 3500 | 64 tables × 12 bits, multi-probe, θ ≈ 2000 |
| Level mixing | Hedge | the fixed A+ mixing (fixed share + hit-aware context) |

Why v0.1 failed: XOR binding is a hash, so one changed token gives an unrelated key; θ = 3500 bits ≈ 0.43 D is
almost random, so 24-bit LSH tables essentially never collide at that distance; the surprise gate threw away
statistics that a count table keeps for free. The surprise gate stays only for creating HDC tiles at high levels.

X1b decides whether HDC stays: (a) KN 5-gram vs (b) KN 5-gram + HDC fallback at T2–T4, same tokens.
If (b) is not at least ~0.05 nats below (a), drop the HDC representation; KHẢM then keeps the counting core,
the sleep phase (library symbols as new tokens, "BPE on syntax trees") and the verification tools.

## v0.3 (agent, 26/12/2026, after M0 passed) — structure for fast training, compact files, long-term growth
Evidence: M0 (reports/M0.md), M1 dev (R-0015), owner directions (proprietary runtime, dedup, compact files).

### Layers, in the order a token goes through them
1. **Exact memory (core, R0).** Kneser-Ney 1–5 + ∞-gram on a suffix array + per-document and stream caches,
   mixed by EM per bin (match length × back-off). Train = counting: 31.8M tokens in 4.7 min on 8 CPU cores.
   Adding data = adding counts (no retraining; mergeable across machines: counts add).
2. **Structured neighbours (HDC, R0), only where structure exists.** Keys bundled from role ⊗ value of a causal
   parser state (code: tokenizer state, scope names). Passed M0 on code (+0.077 nats on test); no gain on prose.
   Next domains to try: maths expressions, tables, Vietnamese syllable/tone roles (BACKLOG).
3. **Learned smoothing (R2, planned, not built).** A small non-transformer model (≤ 50M params, ≤ 20% of train
   compute) that predicts the mixture weights / a residual distribution from the exact layer's statistics
   (match lengths, counts, cache hits). This is where generalisation beyond seen contexts must come from; counts
   alone cannot generalise. Allowed only after R0–R1 options have been tried and measured (protocol 3.2).
4. **Verification (code, maths).** Generated code runs in a sandbox; tests decide. Not built yet (M2).

### Speed rules
- Every train step is a count or a hash insert; no step depends on a gradient through the whole model.
- The expensive part is neighbour search: GPU/TPU matrix product (knn_gpu.py: CUDA, JAX), CPU numba fallback.
- Runtime in Rust later (proprietary), after M1/M2 decide which components stay.

### Size rules (research/compact-files.md)
- Never store what can be rebuilt (HDC keys, indexes: seed + version).
- Count tables succinct (Elias-Fano keys, entropy-coded counts); ∞-gram text as an FM-index; MDL pruning with a
  measured loss budget (≤ 0.5% bits/byte per domain). Measured today (C0): KN5 tables 1.39 GB raw for 31.8M tokens
  vs 27.4 MB for the xz-compressed training text, so the count tables are the first target.

### Honest limit
Counting + neighbours memorise and interpolate; they do not reason. A path towards frontier-level ability needs a
component that generalises (layer 3) and search with verification (layer 4). The gap to a transformer at equal
time is measured in M1 and will decide how much weight layer 3 must carry.
