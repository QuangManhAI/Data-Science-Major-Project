// Dựng mesh từ thư mục ảnh bằng Apple Object Capture (RealityKit PhotogrammetrySession, macOS + chip Apple).
// Build:  swiftc -O photogrammetry.swift -o photogrammetry
// Chạy:   ./photogrammetry <thư_mục_ảnh> <ra.usdz | thư_mục_ra_obj/ | poses.json> [preview|reduced|medium|full|raw] [--unordered] [--no-mask]
import Foundation
import RealityKit

let rawArgs = Array(CommandLine.arguments.dropFirst())
let flags = Set(rawArgs.filter { $0.hasPrefix("--") })
let args = rawArgs.filter { !$0.hasPrefix("--") }
guard args.count >= 2 else {
    print("dùng: photogrammetry <ảnh/> <ra.usdz|ra_dir/> [detail] [--unordered] [--no-mask]")
    exit(2)
}
let input = URL(fileURLWithPath: args[0], isDirectory: true)
let output = URL(fileURLWithPath: args[1])
let details: [String: PhotogrammetrySession.Request.Detail] = [
    "preview": .preview, "reduced": .reduced, "medium": .medium, "full": .full, "raw": .raw,
]
let detail = details[args.count > 2 ? args[2] : "full"] ?? .full

guard PhotogrammetrySession.isSupported else {
    print("máy này không hỗ trợ Object Capture")
    exit(1)
}
var cfg = PhotogrammetrySession.Configuration()
cfg.featureSensitivity = .high        // ảnh độ phân giải thấp / da ít vân ➔ cần nhạy hơn
cfg.sampleOrdering = flags.contains("--unordered") ? .unordered : .sequential
cfg.isObjectMaskingEnabled = !flags.contains("--no-mask")

let session: PhotogrammetrySession
do {
    session = try PhotogrammetrySession(input: input, configuration: cfg)
} catch {
    print("lỗi tạo session: \(error)")
    exit(1)
}

Task {
    do {
        for try await o in session.outputs {
            switch o {
            case .requestProgress(_, let f):
                print(String(format: "tiến độ %.1f%%", f * 100))
            case .requestComplete(_, let r):
                if case .poses(let poses) = r {
                    var out: [[String: Any]] = []
                    for (id, pose) in poses.posesBySample.sorted(by: { $0.key < $1.key }) {
                        let q = pose.rotation.vector
                        let t = pose.translation
                        out.append(["id": id, "q": [q.x, q.y, q.z, q.w].map { Double($0) },
                                    "t": [t.x, t.y, t.z].map { Double($0) }])
                    }
                    let data = try JSONSerialization.data(withJSONObject: ["poses": out], options: [.prettyPrinted])
                    try data.write(to: output)
                    print("ghi \(out.count) pose ➔ \(output.path)")
                } else {
                    print("xong: \(r)")
                }
            case .requestError(_, let e):
                print("lỗi request: \(e)")
                exit(1)
            case .processingComplete where true:
                print("processingComplete")
                exit(0)
            case .invalidSample(let id, let reason):
                print("ảnh hỏng \(id): \(reason)")
            case .skippedSample(let id):
                print("bỏ ảnh \(id)")
            case .automaticDownsampling:
                print("tự giảm độ phân giải (thiếu RAM)")
            case .processingCancelled:
                print("bị huỷ")
                exit(1)
            default:
                break
            }
        }
    } catch {
        print("lỗi: \(error)")
        exit(1)
    }
}

do {
    // ra .json ➔ pose camera từng ảnh (Object Capture tự bundle-adjust) + mesh <cùng tên>.usdz CÙNG session (cùng hệ toạ độ)
    if output.pathExtension == "json" {
        try session.process(requests: [.poses, .modelFile(url: output.deletingPathExtension().appendingPathExtension("usdz"),
                                                          detail: detail)])
    } else {
        try session.process(requests: [.modelFile(url: output, detail: detail)])
    }
} catch {
    print("lỗi process: \(error)")
    exit(1)
}
RunLoop.main.run()
