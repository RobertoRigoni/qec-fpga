library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.bp_pkg.all;
use work.code_pkg.all;

-- Synthesis top: decoder_top with every input registered once, so that in an out-of-context
-- run every timed path is flip-flop to flip-flop (the outputs are already registers inside
-- decoder_top). Same generics and ports as decoder_top; costs one cycle of input latency.
entity decoder_wrap is
  generic (
    Q        : positive := 5;
    MAX_ITER : positive := 10
  );
  port (
    clk        : in  std_logic;
    rst        : in  std_logic;
    start      : in  std_logic;
    lam        : in  signed(Q-1 downto 0);
    syndrome   : in  std_logic_vector(N_C-1 downto 0);
    done       : out std_logic;
    converged  : out std_logic;
    e_hat      : out std_logic_vector(N_V-1 downto 0);
    posteriors : out std_logic_vector(N_V*acc_width(Q, DV_MAX)-1 downto 0);
    iters      : out unsigned(clog2(MAX_ITER+1)-1 downto 0);
    cycles     : out unsigned(15 downto 0)
  );
end entity decoder_wrap;

architecture rtl of decoder_wrap is
  signal rst_r, start_r : std_logic;
  signal lam_r          : signed(Q-1 downto 0);
  signal synd_r         : std_logic_vector(N_C-1 downto 0);

  -- Keep u_dec as its own level, so the hierarchical utilization report has a decoder-only row
  attribute keep_hierarchy : string;
  attribute keep_hierarchy of u_dec : label is "yes";
begin

  process (clk)
  begin
    if rising_edge(clk) then
      rst_r   <= rst;
      start_r <= start;
      lam_r   <= lam;
      synd_r  <= syndrome;
    end if;
  end process;

  u_dec : entity work.decoder_top
    generic map (Q => Q, MAX_ITER => MAX_ITER)
    port map (
      clk        => clk,
      rst        => rst_r,
      start      => start_r,
      lam        => lam_r,
      syndrome   => synd_r,
      done       => done,
      converged  => converged,
      e_hat      => e_hat,
      posteriors => posteriors,
      iters      => iters,
      cycles     => cycles
    );
end architecture rtl;
