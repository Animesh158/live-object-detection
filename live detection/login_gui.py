import tkinter as tk
from tkinter import messagebox, ttk
from auth_system import AuthSystem


class LoginWindow:
    def __init__(self):
        """Initialize the login window"""
        self.auth = AuthSystem()
        self.authenticated_user = None

        self.root = tk.Tk()
        self.root.title("Real Time Object Detection System - Login")
        self.root.geometry("550x750")
        self.root.minsize(500, 700)
        self.root.configure(bg='#1a1a2e')

        self.center_window()

        self.style = ttk.Style()
        self.style.theme_use('clam')
        self.configure_styles()

        self.create_login_page()

    def center_window(self):
        self.root.update_idletasks()
        w = self.root.winfo_width()
        h = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (w // 2)
        y = (self.root.winfo_screenheight() // 2) - (h // 2)
        self.root.geometry(f'{w}x{h}+{x}+{y}')

    def configure_styles(self):
        self.style.configure(
            'Custom.TEntry',
            fieldbackground='#16213e',
            background='#16213e',
            foreground='white',
            borderwidth=0,
            relief='flat'
        )

    def clear_window(self):
        for widget in self.root.winfo_children():
            widget.destroy()

    # ========================= LOGIN PAGE =========================
    def create_login_page(self):
        self.clear_window()

        main_container = tk.Frame(self.root, bg='#1a1a2e')
        main_container.pack(expand=True, fill=tk.BOTH)

        top_frame = tk.Frame(main_container, bg='#16213e', height=130)
        top_frame.pack(fill=tk.X, padx=40, pady=(30, 0))
        top_frame.pack_propagate(False)

        tk.Label(top_frame, text="👁️", font=('Arial', 40),
                 bg='#16213e', fg='#0f3460').pack(pady=15)

        tk.Label(top_frame, text="OBJECT DETECTION",
                 font=('Segoe UI', 16, 'bold'),
                 bg='#16213e', fg='#e94560').pack()

        tk.Label(top_frame, text="AI-Powered Vision System",
                 font=('Segoe UI', 10),
                 bg='#16213e', fg='#94a3b8').pack()

        content = tk.Frame(main_container, bg='#1a1a2e')
        content.pack(expand=True, fill=tk.BOTH, padx=60, pady=20)

        tk.Label(content, text="Welcome Back",
                 font=('Segoe UI', 18, 'bold'),
                 bg='#1a1a2e', fg='white').pack(pady=5)

        tk.Label(content, text="Sign in to continue",
                 font=('Segoe UI', 10),
                 bg='#1a1a2e', fg='#94a3b8').pack(pady=(0, 20))

        # Username
        tk.Label(content, text="👤 Username",
                 font=('Segoe UI', 10, 'bold'),
                 bg='#1a1a2e', fg='#94a3b8').pack(anchor=tk.W)

        user_box = tk.Frame(content, bg='#16213e', highlightbackground='#0f3460', highlightthickness=2)
        user_box.pack(fill=tk.X, pady=8)

        self.username_entry = tk.Entry(user_box, font=('Segoe UI', 12),
                                       bg='#16213e', fg='white',
                                       relief='flat', insertbackground='white')
        self.username_entry.pack(fill=tk.X, padx=15, pady=12)
        self.username_entry.focus()

        # Password
        tk.Label(content, text="🔒 Password",
                 font=('Segoe UI', 10, 'bold'),
                 bg='#1a1a2e', fg='#94a3b8').pack(anchor=tk.W)

        pass_box = tk.Frame(content, bg='#16213e', highlightbackground='#0f3460', highlightthickness=2)
        pass_box.pack(fill=tk.X, pady=8)

        self.password_entry = tk.Entry(pass_box, show='●',
                                       font=('Segoe UI', 12),
                                       bg='#16213e', fg='white',
                                       relief='flat', insertbackground='white')
        self.password_entry.pack(fill=tk.X, padx=15, pady=12)

        self.password_entry.bind('<Return>', lambda e: self.login())

        # Login button
        tk.Button(content, text="LOGIN",
                  command=self.login,
                  bg='#e94560', fg='white',
                  font=('Segoe UI', 11, 'bold'),
                  relief='flat',
                  activebackground='#d63447').pack(fill=tk.X, pady=20)

        # Register
        tk.Button(content, text="CREATE NEW ACCOUNT",
                  command=self.create_register_page,
                  bg='#2ecc71', fg='white',
                  font=('Segoe UI', 11, 'bold'),
                  relief='flat',
                  activebackground='#27ae60').pack(fill=tk.X)

    # ========================= REGISTER PAGE =========================
    def create_register_page(self):
        self.clear_window()

        main_container = tk.Frame(self.root, bg='#1a1a2e')
        main_container.pack(expand=True, fill=tk.BOTH)

        top_frame = tk.Frame(main_container, bg='#16213e', height=130)
        top_frame.pack(fill=tk.X, padx=40, pady=(40, 0))
        top_frame.pack_propagate(False)

        tk.Label(top_frame, text="📝", font=('Arial', 45),
                 bg='#16213e', fg='#0f3460').pack(pady=15)

        tk.Label(top_frame, text="CREATE ACCOUNT",
                 font=('Segoe UI', 16, 'bold'),
                 bg='#16213e', fg='#e94560').pack()

        content = tk.Frame(main_container, bg='#1a1a2e')
        content.pack(expand=True, fill=tk.BOTH, padx=60, pady=25)

        # Username
        tk.Label(content, text="👤 Username",
                 font=('Segoe UI', 10, 'bold'),
                 bg='#1a1a2e', fg='#94a3b8').pack(anchor=tk.W)

        user_box = tk.Frame(content, bg='#16213e', highlightbackground='#0f3460', highlightthickness=2)
        user_box.pack(fill=tk.X, pady=8)

        self.reg_username_entry = tk.Entry(user_box,
                                           font=('Segoe UI', 11),
                                           bg='#16213e', fg='white',
                                           relief='flat', insertbackground='white')
        self.reg_username_entry.pack(fill=tk.X, padx=15, pady=10)

        # Password
        tk.Label(content, text="🔒 Password",
                 font=('Segoe UI', 10, 'bold'),
                 bg='#1a1a2e', fg='#94a3b8').pack(anchor=tk.W)

        pass_box = tk.Frame(content, bg='#16213e', highlightbackground='#0f3460', highlightthickness=2)
        pass_box.pack(fill=tk.X, pady=8)

        self.reg_password_entry = tk.Entry(pass_box, show='●',
                                           font=('Segoe UI', 11),
                                           bg='#16213e', fg='white',
                                           relief='flat', insertbackground='white')
        self.reg_password_entry.pack(fill=tk.X, padx=15, pady=10)

        # Confirm
        tk.Label(content, text="🔒 Confirm Password",
                 font=('Segoe UI', 10, 'bold'),
                 bg='#1a1a2e', fg='#94a3b8').pack(anchor=tk.W)

        confirm_box = tk.Frame(content, bg='#16213e', highlightbackground='#0f3460', highlightthickness=2)
        confirm_box.pack(fill=tk.X, pady=8)

        self.reg_confirm_entry = tk.Entry(confirm_box, show='●',
                                          font=('Segoe UI', 11),
                                          bg='#16213e', fg='white',
                                          relief='flat', insertbackground='white')
        self.reg_confirm_entry.pack(fill=tk.X, padx=15, pady=10)

        # Buttons
        tk.Button(content, text="CREATE ACCOUNT",
                  command=self.register,
                  bg='#2ecc71', fg='white',
                  font=('Segoe UI', 11, 'bold'),
                  relief='flat').pack(fill=tk.X, pady=20)

        tk.Button(content, text="← BACK TO LOGIN",
                  command=self.create_login_page,
                  bg='#0f3460', fg='white',
                  font=('Segoe UI', 10, 'bold'),
                  relief='flat').pack(fill=tk.X)

    # ========================= LOGIC =========================
    def login(self):
        username = self.username_entry.get().strip()
        password = self.password_entry.get()

        success, message = self.auth.login(username, password)

        if success:
            self.authenticated_user = username
            messagebox.showinfo("Login Successful", f"Welcome {username}!")
            self.root.destroy()
        else:
            messagebox.showerror("Login Failed", message)
            self.password_entry.delete(0, tk.END)

    def register(self):
        username = self.reg_username_entry.get().strip()
        password = self.reg_password_entry.get()
        confirm = self.reg_confirm_entry.get()

        if not username or not password:
            messagebox.showerror("Error", "All fields are required")
            return

        if password != confirm:
            messagebox.showerror("Error", "Passwords do not match")
            self.reg_confirm_entry.delete(0, tk.END)
            return

        success, message = self.auth.register(username, password)

        if success:
            messagebox.showinfo(
                "Account Created",
                "Account created successfully!\nPlease log in."
            )
            self.create_login_page()
            self.username_entry.insert(0, username)
            self.password_entry.focus()
        else:
            messagebox.showerror("Registration Failed", message)

    def run(self):
        self.root.mainloop()
        return self.authenticated_user


def authenticate():
    login_window = LoginWindow()
    return login_window.run()
