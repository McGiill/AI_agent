import os
import platform
import subprocess
import requests
import traceback
from dotenv import load_dotenv

# [중요] MoviePy 1.x와 최신 Pillow 호환성 패치
import PIL.Image

if not hasattr(PIL.Image, "ANTIALIAS"):
    PIL.Image.ANTIALIAS = PIL.Image.LANCZOS

# LangChain / AI 관련
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from openai import OpenAI
from tavily import TavilyClient

# 영상 편집 관련
from moviepy.editor import AudioFileClip, VideoFileClip, concatenate_videoclips

load_dotenv(override=True)

# -----------------------------------------------------------
# 1. 도구(Tools) 정의
# -----------------------------------------------------------


@tool
def search_news_by_keyword(keyword: str) -> str:
    """
    뉴스 주제를 입력받아 Tavily로 '심층(Advanced)' 뉴스를 검색합니다.
    단순 헤드라인뿐만 아니라 Tavily가 생성한 종합 요약과 상세 내용을 반환합니다.
    """
    print(f"\n[Tool] 🕵️‍♂️ 뉴스 심층 검색 중: '{keyword}'")
    try:
        tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

        # [핵심 수정 사항]
        # 1. search_depth="advanced": 더 깊이 크롤링하여 양질의 데이터 확보
        # 2. include_answer=True: Tavily가 직접 생성한 '종합 요약 답변' 포함
        # 3. days=7: 너무 최신(1일)만 찾으면 내용이 없을 수 있어 1주일치로 범위 확대
        # 4. max_results=5: 참조 문서 개수 증가
        response = tavily.search(
            query=f"{keyword} 관련 주요 이슈 및 상세 분석 보도",  # 검색어 구체화
            topic="news",
            days=7,
            search_depth="advanced",
            max_results=5,
            include_answer=True,
        )

        result_text = ""

        # 1. Tavily의 AI 종합 요약 (가장 질이 좋음)
        if response.get("answer"):
            result_text += f"==== [AI 종합 요약] ====\n{response['answer']}\n\n"

        # 2. 개별 뉴스 상세 리스트
        result_text += "==== [관련 뉴스 상세] ====\n"
        for i, item in enumerate(response["results"]):
            title = item.get("title", "제목 없음")
            content = item.get("content", "내용 없음")
            url = item.get("url", "")

            # 내용이 너무 짧으면 건너뛰거나 표시
            if len(content) < 50:
                continue

            result_text += f"#{i+1}. {title}\n- 내용: {content}\n- 출처: {url}\n\n"

        print(f"✅ 심층 검색 완료 (AI 요약 포함)")
        return result_text

    except Exception as e:
        return f"검색 실패: {str(e)}"


@tool
def save_news_summary(content: str) -> str:
    """뉴스 내용을 요약하여 텍스트 파일로 저장합니다."""
    print(f"\n[Tool] 📝 뉴스 요약본 저장 중...")
    save_path = "news_summary.txt"
    try:
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"✅ 저장 완료: {save_path}")
        return f"저장 완료: {save_path}"
    except Exception as e:
        return f"저장 실패: {str(e)}"


@tool
def text_to_speech_file(script_text: str) -> str:
    """대본을 입력받아 MP3 파일로 변환합니다."""
    print("\n[Tool] 🎙️ 성우 녹음 중 (TTS)...")
    client = OpenAI()

    response = client.audio.speech.create(
        model="tts-1",
        voice="alloy",
        input=script_text,
    )

    save_path = "news_audio.mp3"
    with open(save_path, "wb") as f:
        f.write(response.content)

    print(f"✅ 오디오 생성 완료: {save_path}")
    return save_path


@tool
def download_stock_videos(query: str, count: int = 3) -> str:
    """
    Pexels에서 영상을 다운로드합니다. 영어 키워드 필수.
    """
    print(f"\n[Tool] 🎬 Pexels 영상 다운로드 시도: '{query}'")
    api_key = os.environ.get("PEXELS_API_KEY")
    if not api_key:
        return "오류: PEXELS_API_KEY 없음"
    headers = {"Authorization": api_key}

    if not os.path.exists("temp_videos"):
        os.makedirs("temp_videos")

    def download_from_pexels(search_query, orientation):
        url = f"https://api.pexels.com/videos/search?query={search_query}&per_page={count}&orientation={orientation}&size=medium"
        res = requests.get(url, headers=headers)
        return res.json().get("videos", [])

    print(f"   👉 1차 시도: 세로(Portrait) 영상 검색...")
    videos_data = download_from_pexels(query, "portrait")

    if not videos_data:
        print(f"   ⚠️ 세로 영상 없음. 가로(Landscape) 영상으로 대체합니다.")
        videos_data = download_from_pexels(query, "landscape")

    if not videos_data:
        print(f"   ⚠️ '{query}' 관련 영상 없음. 기본 영상 사용.")
        videos_data = download_from_pexels("Abstract technology", "portrait")

    if not videos_data:
        return "오류: 영상을 찾을 수 없습니다."

    saved_paths = []
    for i, video in enumerate(videos_data):
        video_files = video.get("video_files", [])
        best = next(
            (v for v in video_files if v["width"] >= 720 or v["height"] >= 720),
            video_files[0],
        )

        save_file = f"temp_videos/clip_{i}.mp4"
        print(f"   ⬇️ 다운로드 중... ({i+1}/{len(videos_data)})")
        with open(save_file, "wb") as f:
            f.write(requests.get(best["link"]).content)
        saved_paths.append(save_file)

    return ",".join(saved_paths)


@tool
def create_final_video(audio_path: str, video_paths_str: str) -> str:
    """
    오디오와 비디오를 합쳐 9:16(1080x1920) 쇼츠 영상을 만듭니다.
    """
    print("\n[Tool] 🎞️ 쇼츠 영상 편집 시작 (Smart Crop)...")

    if not video_paths_str or "오류" in video_paths_str:
        return "오류: 비디오 파일 경로가 잘못되었습니다."

    video_paths = video_paths_str.split(",")
    target_w, target_h = 1080, 1920

    try:
        audio = AudioFileClip(audio_path)
        clips = []

        for p in video_paths:
            if os.path.exists(p):
                clip = VideoFileClip(p)

                # 리사이즈 & 크롭
                if clip.h != target_h:
                    clip = clip.resize(height=target_h)

                if clip.w < target_w:
                    clip = clip.resize(width=target_w)

                clip = clip.crop(
                    x1=clip.w / 2 - target_w / 2, width=target_w, height=target_h
                )
                clips.append(clip)

        if not clips:
            return "오류: 유효한 비디오 클립이 없습니다."

        final_clips = []
        curr_len = 0
        while curr_len < audio.duration:
            for clip in clips:
                clip = clip.without_audio()
                final_clips.append(clip)
                curr_len += clip.duration
                if curr_len >= audio.duration:
                    break

        final = concatenate_videoclips(final_clips, method="compose")
        final = final.subclip(0, audio.duration).set_audio(audio)

        output = "final_shorts.mp4"

        # [에러 방지] ffmpeg 프로세스 종료를 위해 close() 호출 준비
        final.write_videofile(
            output,
            fps=24,
            codec="libx264",
            audio_codec="aac",
            verbose=False,
            logger=None,
        )

        # [추가됨] 리소스 해제 (WinError 6 방지용)
        final.close()
        audio.close()
        for c in clips:
            c.close()

        print(f"🎉 쇼츠 영상 렌더링 완료: {output}")
        return output

    except Exception as e:
        print(f"\n❌ [CRITICAL ERROR] 영상 편집 중 오류 발생!")
        traceback.print_exc()
        return f"편집 실패: {str(e)}"


@tool
def play_video_file(file_path: str) -> str:
    """완성된 영상을 재생합니다."""
    if not os.path.exists(file_path):
        return "파일 없음"
    print(f"\n[Tool] 🍿 영상 재생: {file_path}")
    if platform.system() == "Windows":
        os.startfile(file_path)
    elif platform.system() == "Darwin":
        subprocess.call(["open", file_path])
    else:
        subprocess.call(["xdg-open", file_path])
    return "재생 성공"


# -----------------------------------------------------------
# 2. 메인 실행
# -----------------------------------------------------------


def main():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    tools = [
        search_news_by_keyword,
        save_news_summary,
        text_to_speech_file,
        download_stock_videos,
        create_final_video,
        play_video_file,
    ]

    agent_executor = create_react_agent(llm, tools)

    print("🚀 AI 쇼츠(Shorts) 제작 에이전트 시작!")
    topic = input("주제 입력 (예: 부동산, 비트코인): ")

    system_msg = """
    당신은 '유튜브 쇼츠 뉴스 제작자'입니다. 
    사용자의 주제로 9:16 비율(세로) 영상을 완성하세요.

    [필수 언어 규칙 - 엄수할 것]
    1. 뉴스 요약 파일(news_summary.txt): 무조건 **'한국어(Korean)'**로 작성하세요.
    2. 영상 대본: 무조건 **'한국어(Korean)'**로 작성하세요.
    3. Pexels 영상 검색어: 무조건 **'영어(English)'**로 번역해서 사용하세요.

    [작업 순서]
    1. 뉴스 검색 (search_news_by_keyword)
    2. **뉴스 내용을 한국어로 요약하여 저장 (save_news_summary)**
    3. 한국어 대본 작성 및 오디오 생성 (text_to_speech_file)
    4. 영어 키워드로 영상 다운로드 (download_stock_videos)
    5. 최종 영상 편집 (create_final_video)
    6. 영상 재생 (play_video_file)
    """

    print("\n[진행 상황]")
    for event in agent_executor.stream(
        {
            "messages": [
                ("system", system_msg),
                ("user", f"'{topic}' 쇼츠 영상 만들어줘."),
            ]
        },
        stream_mode="values",
        config={"recursion_limit": 50},
    ):
        last_msg = event["messages"][-1]
        if last_msg.type == "ai" and last_msg.content:
            print(f"\n🤖 생각: {last_msg.content}")


if __name__ == "__main__":
    main()
