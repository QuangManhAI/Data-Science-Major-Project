// Mặt nạ người (Apple Vision, chạy trên máy) cho từng frame: <ảnh_vào_dir> <mask_ra_dir>. Ra PNG xám cùng tên (255 = người).
// Dùng để khắc màng lấp khe tay–thân / giữa hai chân của bản quét thân (identity/scan/carve_body.py).
import Foundation
import Vision
import CoreImage
import ImageIO
import UniformTypeIdentifiers

let args = CommandLine.arguments
let inDir = URL(fileURLWithPath: args[1]), outDir = URL(fileURLWithPath: args[2])
try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
let files = try FileManager.default.contentsOfDirectory(at: inDir, includingPropertiesForKeys: nil)
    .filter { $0.pathExtension.lowercased() == "jpg" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
let ctx = CIContext()
var n = 0
for f in files {
    guard let src = CGImageSourceCreateWithURL(f as CFURL, nil),
          let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { continue }
    let req = VNGeneratePersonSegmentationRequest()
    req.qualityLevel = .accurate
    req.outputPixelFormat = kCVPixelFormatType_OneComponent8
    try VNImageRequestHandler(cgImage: img, options: [:]).perform([req])
    guard let buf = req.results?.first?.pixelBuffer else { continue }
    let ci = CIImage(cvPixelBuffer: buf)
    let sx = CGFloat(img.width) / ci.extent.width, sy = CGFloat(img.height) / ci.extent.height
    let scaled = ci.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
    guard let cg = ctx.createCGImage(scaled, from: CGRect(x: 0, y: 0, width: img.width, height: img.height),
                                     format: .L8, colorSpace: CGColorSpaceCreateDeviceGray()) else { continue }
    let out = outDir.appendingPathComponent(f.deletingPathExtension().lastPathComponent + ".png")
    let dst = CGImageDestinationCreateWithURL(out as CFURL, UTType.png.identifier as CFString, 1, nil)!
    CGImageDestinationAddImage(dst, cg, nil)
    CGImageDestinationFinalize(dst)
    n += 1
}
print("person_masks: \(n)/\(files.count) ➔ \(outDir.path)")
