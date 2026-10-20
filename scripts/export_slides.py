import os
import shutil
import win32com.client

def export_presentation():
    workspace = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    pptx_path = os.path.join(workspace, "presentation", "AlwaysLate_Mid_Viva.pptx")
    out_dir = os.path.join(workspace, "presentation", "slide_images")
    presentations_out_dir = os.path.join(workspace, "presentations", "slide_images")
    
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(presentations_out_dir, exist_ok=True)

    print(f"Opening presentation: {pptx_path}")
    ppt_app = win32com.client.Dispatch("PowerPoint.Application")
    # Open presentation (ReadOnly=True, Untitled=False, WithWindow=False)
    pres = ppt_app.Presentations.Open(pptx_path, True, False, False)
    
    count = pres.Slides.Count
    print(f"Exporting {count} slides to {out_dir}...")
    for i in range(1, count + 1):
        out_file = os.path.join(out_dir, f"slide_{i:02d}.png")
        pres.Slides(i).Export(out_file, "PNG", 1920, 1080)
        shutil.copyfile(out_file, os.path.join(presentations_out_dir, f"slide_{i:02d}.png"))
        print(f"  * Exported slide {i:02d}/{count}")

    pres.Close()
    ppt_app.Quit()
    print("Export complete!")

if __name__ == "__main__":
    export_presentation()
