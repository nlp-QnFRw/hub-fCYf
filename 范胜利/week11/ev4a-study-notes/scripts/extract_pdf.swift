import Foundation
import PDFKit

guard CommandLine.arguments.count > 1 else {
    FileHandle.standardError.write("usage: swift extract_pdf.swift <file.pdf>\n".data(using: .utf8)!)
    exit(2)
}

let url = URL(fileURLWithPath: CommandLine.arguments[1])
guard let doc = PDFDocument(url: url) else {
    FileHandle.standardError.write("cannot open PDF: \(url.path)\n".data(using: .utf8)!)
    exit(2)
}

for i in 0..<doc.pageCount {
    if let page = doc.page(at: i) {
        if let text = page.string, !text.isEmpty {
            print("--- page \(i + 1) ---")
            print(text)
        }
    }
}
